#!/usr/bin/env python3
"""Parallel CPU benchmark runner, shard merger, and leaderboard cross-check (TV2).

Implements the Stage 1 automation pipeline in PLAN.md:
- Locks fixed 6-scenario proxy set (``proxy_6``) covering all 6 validation
  buildings and all 5 weather stations.
- Runs scenarios in parallel (default 4 workers/session, fallback 2 workers)
  without modifying ``smart_buildings/evaluate.py``.
- Supports global N-way session sharding via ``--shard-index`` /
  ``--total-shards`` sharing a single ``--run-id``.
- Writes one CSV per session to
  ``data/shard_<run_id>_<owner>_<session_id>_s<index>of<total>.csv``, upserts by
  ``(run_id, policy_id, split_type, scenario_id)`` into
  ``artifacts/results/per_scenario_results.csv``, computes mean/median/worst,
  cross-checks ``score_leaderboard.py``, and records ``artifacts/manifests/<run_id>.json``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.manifest import (
    VAL_BUILDING_IDS,
    RunTimer,
    get_git_commit_hash,
    save_manifest,
)
from src.utils.sharding import select_shard

# Fixed 6-scenario Proxy set covering all 6 validation buildings and all 5 weather stations.
PROXY_6_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_4", "denver_2"),
    ("building_train_2", "phoenix_6"),
    ("building_train_5", "singapore_4"),
    ("building_train_7", "atlanta_8"),
    ("building_train_8", "phoenix_4"),
)

SMOKE_DEFAULT_SCENARIOS: tuple[tuple[str, str], ...] = (
    ("building_train_1", "fairbanks_1"),
    ("building_train_8", "phoenix_4"),
)

DEFAULT_SCENARIOS_DIR = Path("smart_buildings/training_scenarios")
DEFAULT_BASELINE_RETURNS = Path("baseline_returns.json")
DEFAULT_RESULTS_CSV = Path("artifacts/results/per_scenario_results.csv")
DEFAULT_SHARDS_DIR = Path("data")
DEFAULT_EVAL_TREES_DIR = Path("data/eval_trees")
DEFAULT_MANIFEST_DIR = Path("artifacts/manifests")

RESULTS_COLUMNS = [
    "run_id",
    "policy_id",
    "split_type",
    "scenario_id",
    "building_id",
    "weather",
    "total_steps",
    "total_reward",
    "mean_reward",
    "abs_mean_reward",
    "productivity_regret",
    "energy_cost",
    "carbon_emission",
    "inference_ms_per_step",
    "wall_time_sec",
    "nan_count",
]


def build_shard_path(
    run_id: str,
    owner: str,
    session_id: str,
    shard_index: int,
    total_shards: int,
    shards_dir: Path = DEFAULT_SHARDS_DIR,
) -> Path:
    """Build a collision-resistant path for one Kaggle session shard."""
    for label, value in (
        ("run_id", run_id),
        ("owner", owner),
        ("session_id", session_id),
    ):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
            raise ValueError(f"{label} must be a filesystem-safe identifier.")
    if run_id.endswith("."):
        raise ValueError("run_id cannot end with a dot.")
    if total_shards <= 0 or not 0 <= shard_index < total_shards:
        raise ValueError(
            f"shard_index must be in [0, {total_shards - 1}], got {shard_index}"
        )
    return shards_dir / (
        f"shard_{run_id}_{owner}_{session_id}_s{shard_index}of{total_shards}.csv"
    )


def _resolve_policy_class(policy_id: str) -> type[Any]:
    """Lazily resolve policy class by key without mutating smart_buildings/evaluate.py."""
    from smart_buildings.evaluate import POLICY_MAP

    if policy_id in POLICY_MAP:
        return POLICY_MAP[policy_id]

    if policy_id == "v28_base":
        from src.policies.v28_base import ApexZeroRegretV28

        return ApexZeroRegretV28
    if policy_id == "v28_reactive":
        from src.policies.multi_teacher_oracle import V28Reactive

        return V28Reactive
    if policy_id == "v28_lookahead":
        from src.policies.multi_teacher_oracle import V28Lookahead

        return V28Lookahead
    if policy_id == "multi_teacher_oracle":
        from src.policies.multi_teacher_oracle import MultiTeacherOracle

        return MultiTeacherOracle

    available = sorted(
        set(POLICY_MAP.keys())
        | {"v28_base", "v28_reactive", "v28_lookahead", "multi_teacher_oracle", "ensemble"}
    )
    raise ValueError(f"Unknown policy_id '{policy_id}'. Available: {available}")


def load_student_config(
    path: Path, policy_id: str
) -> tuple[list[Path], dict[str, Any]]:
    """Validate the member bundles and record identities independently of mount paths."""
    import torch

    config = json.loads(path.read_text(encoding="utf-8"))
    members = config["members"]
    ensemble = policy_id == "ensemble"
    valid_member_counts = (2, 3) if ensemble else (1,)
    if not isinstance(members, list) or len(members) not in valid_member_counts:
        raise ValueError(f"Invalid member count for policy {policy_id!r}.")
    discrete_member = config.get("discrete_member", 0)
    if type(discrete_member) is not int or not 0 <= discrete_member < len(members):
        raise ValueError("discrete_member must be a valid integer member index.")

    checkpoints = []
    identities = []
    for member in members:
        checkpoint_path = (path.parent / member["checkpoint"]).resolve(strict=True)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        run_id = checkpoint.get("run_id") if isinstance(checkpoint, dict) else None
        if not isinstance(run_id, str) or not re.fullmatch(r"[a-z0-9_]+", run_id):
            raise ValueError(f"Invalid checkpoint run_id in {checkpoint_path}.")
        if ensemble:
            bundle = checkpoint_path.parent
            config_path = bundle / "model_config.json"
            manifest_path = bundle / f"manifest_public_{run_id}.json"
            bundle_config = json.loads(config_path.read_text(encoding="utf-8"))
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                bundle_config.pop("run_id", None) != run_id
                or manifest.get("run_id") != run_id
                or bundle_config != checkpoint["model_config"]
            ):
                raise ValueError(f"Checkpoint, config and manifest do not match in {bundle}.")

        weight = float(member.get("weight", 1))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("Member weights must be finite and nonnegative.")
        with checkpoint_path.open("rb") as checkpoint_file:
            digest = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
        checkpoints.append(checkpoint_path)
        identities.append({"run_id": run_id, "sha256": digest, "weight": weight})

    if len({member["run_id"] for member in identities}) != len(identities):
        raise ValueError("Student benchmark members must have distinct run IDs.")
    if not any(member["weight"] > 0 for member in identities):
        raise ValueError("At least one student member must have positive weight.")
    return checkpoints, {
        "policy_id": policy_id,
        "members": identities,
        "discrete_member": discrete_member,
        "evaluation_commit": get_git_commit_hash(),
    }


def resolve_scenarios(
    split_type: str,
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
    scenarios_override: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Return ordered list of (building_id, weather) pairs for the requested split."""
    if scenarios_override:
        pairs: list[tuple[str, str]] = []
        for item in scenarios_override:
            if "/" not in item:
                raise ValueError(f"Scenario must be 'building/weather', got '{item}'")
            b, w = item.split("/", 1)
            pairs.append((b, w))
        return pairs

    if split_type == "smoke":
        return list(SMOKE_DEFAULT_SCENARIOS)
    if split_type == "proxy_6":
        return list(PROXY_6_SCENARIOS)
    if split_type == "full_30":
        from smart_buildings.evaluate import discover_config_dirs

        dirs = discover_config_dirs(scenarios_dir)
        pairs = [(d.parent.name, d.name) for d in dirs]
        val_pairs = [(b, w) for (b, w) in pairs if b in VAL_BUILDING_IDS]
        if len(val_pairs) != 30:
            raise RuntimeError(
                f"Expected 30 validation scenarios in {scenarios_dir}, found {len(val_pairs)}"
            )
        return sorted(val_pairs)
    if split_type == "custom":
        from smart_buildings.evaluate import discover_config_dirs

        dirs = discover_config_dirs(scenarios_dir)
        return sorted((d.parent.name, d.name) for d in dirs)

    raise ValueError(
        f"Unsupported split_type='{split_type}'. Expected one of: smoke, proxy_6, full_30, custom"
    )


def _get_peak_ram_mb() -> float:
    try:
        import psutil

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024**2), 2)
    except Exception:
        return 0.0


def evaluate_single_scenario(task: dict[str, Any]) -> dict[str, Any]:
    """Worker entry point: evaluate one (policy_id, building, weather) scenario."""
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")

    from smart_buildings.evaluate import (
        create_building_meta_data,
        get_policy_action,
        initialize_policy,
        load_hybrid_environment,
        validate_action,
    )
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker

    run_id = str(task["run_id"])
    policy_id = str(task["policy_id"])
    split_type = str(task["split_type"])
    building_id = str(task["building_id"])
    weather = str(task["weather"])
    scenarios_dir = Path(task["scenarios_dir"])
    num_steps = int(task["num_steps"])
    eval_tree_dir = Path(task["eval_tree_dir"])

    scenario_id = f"{building_id}/{weather}"
    input_dir = scenarios_dir / building_id / weather
    gin_config_path = input_dir / "config.gin"
    if not gin_config_path.exists():
        raise FileNotFoundError(f"Missing scenario config.gin: {gin_config_path}")

    t_start = time.perf_counter()
    env = load_hybrid_environment(gin_config_path)
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0

    building_meta_data = create_building_meta_data(env, input_dir)
    action_spec = env.action_spec()
    checkpoint_paths = task.get("student_checkpoints")
    if checkpoint_paths:
        from smart_buildings.baselines.transfer_policy import TransferPolicy

        members = [
            TransferPolicy(
                building_meta_data, action_spec, checkpoint_path=Path(path), device_name="cpu"
            )
            for path in checkpoint_paths
        ]
        if policy_id == "ensemble":
            from src.models.ensemble_wrapper import EnsembleWrapper

            student_config = task["student_policy"]
            policy = EnsembleWrapper(
                members,
                [member["weight"] for member in student_config["members"]],
                discrete_member=student_config["discrete_member"],
            )
        else:
            policy = members[0]
    else:
        policy_cls = _resolve_policy_class(policy_id)
        policy = initialize_policy(policy_cls, building_meta_data, action_spec)

    tracker.reset()
    obs = tracker.last_obs
    nan_count = 0
    infer_times: list[float] = []

    for _ in range(num_steps):
        t0 = time.perf_counter()
        raw_action = get_policy_action(policy, obs)
        infer_times.append(time.perf_counter() - t0)

        action = validate_action(raw_action, action_spec)
        if not np.all(np.isfinite(action["continuous_action"])) or not np.all(
            np.isfinite(action["discrete_action"])
        ):
            nan_count += 1
            raise ValueError(
                f"Non-finite action detected for {policy_id} on {scenario_id}"
            )

        action["continuous_action"] = np.clip(
            action["continuous_action"], -1.0, 1.0
        ).astype(np.float32)
        action["discrete_action"] = np.clip(action["discrete_action"], 0, 1).astype(
            np.int32
        )

        obs, reward, terminated, truncated, _ = tracker.step(action)
        if not math.isfinite(float(reward)):
            nan_count += 1
        if terminated or truncated:
            break

    wall_sec = time.perf_counter() - t_start
    rewards = [float(r) for r in tracker.rewards]
    total_steps = len(rewards)
    total_reward = float(sum(rewards))
    mean_reward = total_reward / total_steps if total_steps > 0 else 0.0
    abs_mean_reward = abs(mean_reward)
    if not math.isfinite(total_reward) or not math.isfinite(abs_mean_reward):
        nan_count += 1

    rc = tracker.reward_components or []
    prod_regret = float(sum(x.get("normalized_productivity_regret", 0.0) for x in rc))
    energy_cost = float(sum(x.get("normalized_energy_cost", 0.0) for x in rc))
    carbon_em = float(sum(x.get("normalized_carbon_emission", 0.0) for x in rc))
    infer_ms = (
        round((sum(infer_times) / len(infer_times)) * 1000.0, 4)
        if infer_times
        else 0.0
    )

    # Write compatible summary.json so score_leaderboard.py can cross-check 8640-step runs.
    summary_dir = eval_tree_dir / building_id / weather / policy_id
    summary_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "policy": policy_id,
        "total_reward": total_reward,
        "total_steps": total_steps,
        "avg_reward": mean_reward,
        "inference_ms_per_step": infer_ms,
        "nan_count": nan_count,
        "total_normalized_productivity_regret": prod_regret,
        "total_normalized_energy_cost": energy_cost,
        "total_normalized_carbon_emission": carbon_em,
    }
    summary_path = summary_dir / "summary.json"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=summary_dir,
            prefix=f".{summary_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            temporary_path = Path(f.name)
            json.dump(summary, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, summary_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return {
        "run_id": run_id,
        "policy_id": policy_id,
        "split_type": split_type,
        "scenario_id": scenario_id,
        "building_id": building_id,
        "weather": weather,
        "total_steps": total_steps,
        "total_reward": total_reward,
        "mean_reward": mean_reward,
        "abs_mean_reward": abs_mean_reward,
        "productivity_regret": prod_regret,
        "energy_cost": energy_cost,
        "carbon_emission": carbon_em,
        "inference_ms_per_step": infer_ms,
        "wall_time_sec": round(wall_sec, 3),
        "nan_count": nan_count,
        "peak_ram_mb": _get_peak_ram_mb(),
    }


def run_tasks_parallel(
    tasks: list[dict[str, Any]],
    workers: int = 4,
    fallback_workers: int = 2,
) -> list[dict[str, Any]]:
    """Run evaluation tasks with ProcessPoolExecutor, falling back gracefully on pool errors."""
    if not tasks:
        return []
    workers = max(1, min(workers, len(tasks)))
    if workers == 1:
        return [evaluate_single_scenario(t) for t in tasks]

    def _run_pool(max_workers: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = {pool.submit(evaluate_single_scenario, t): t for t in tasks}
            for fut in concurrent.futures.as_completed(futures):
                t = futures[fut]
                res = fut.result()
                print(
                    f"  [done] {res['policy_id']} | {res['scenario_id']} | "
                    f"steps={res['total_steps']} | score={res['abs_mean_reward']:.5f} | "
                    f"infer={res['inference_ms_per_step']:.3f}ms/step | "
                    f"wall={res['wall_time_sec']:.1f}s"
                )
                rows.append(res)
        return rows

    try:
        return _run_pool(workers)
    except Exception as exc:
        if fallback_workers < workers and fallback_workers >= 1:
            print(
                f"[Benchmark] Pool with {workers} workers failed ({exc}); "
                f"retrying with fallback_workers={fallback_workers}..."
            )
            return _run_pool(fallback_workers)
        raise


def write_shard_csv(
    rows: list[dict[str, Any]], shard_path: Path, overwrite: bool = False
) -> Path:
    """Persist one session shard without replacing an existing shard."""
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for col in RESULTS_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[RESULTS_COLUMNS]
    mode = "w" if overwrite else "x"
    with shard_path.open(mode, encoding="utf-8", newline="") as output_file:
        df.to_csv(output_file, index=False)
    return shard_path


def write_shard_manifest(
    rows: list[dict[str, Any]],
    shard_path: Path,
    *,
    owner: str,
    session_id: str,
    shard_index: int,
    total_shards: int,
    run_id: str,
    split_type: str,
    overwrite: bool = False,
    student_policy: dict[str, Any] | None = None,
) -> Path:
    """Write Shard Manifest JSON beside the benchmark CSV."""
    manifest_path = shard_path.with_suffix(".json")
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(
            f"Shard manifest already exists: {manifest_path}. "
            "Use --overwrite-shard to replace the shard and manifest."
        )
    policies = sorted({str(row["policy_id"]) for row in rows})
    scenario_ids = sorted({str(row["scenario_id"]) for row in rows})
    payload = {
        "kind": "benchmark_shard",
        "run_id": run_id,
        "owner": owner,
        "session_id": session_id,
        "shard_index": shard_index,
        "total_shards": total_shards,
        "split": split_type,
        "policies": policies,
        "scenario_ids": scenario_ids,
    }
    if student_policy is not None:
        payload["student_policy"] = student_policy
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=manifest_path.parent,
            prefix=f".{manifest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            json.dump(payload, output_file, indent=2)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, manifest_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return manifest_path


def upsert_per_scenario_results(
    shard_paths: list[Path],
    results_csv: Path = DEFAULT_RESULTS_CSV,
) -> pd.DataFrame:
    """Merge shard CSVs and upsert by (run_id, policy_id, split_type, scenario_id)."""
    frames = [pd.read_csv(p) for p in shard_paths if p.exists() and p.stat().st_size > 0]
    if not frames:
        raise RuntimeError(f"No non-empty shard files found: {shard_paths}")

    new_df = pd.concat(frames, ignore_index=True)
    if results_csv.exists() and results_csv.stat().st_size > 0:
        existing_df = pd.read_csv(results_csv)
        combined = pd.concat([existing_df, new_df], ignore_index=True)
    else:
        results_csv.parent.mkdir(parents=True, exist_ok=True)
        combined = new_df

    key_cols = ["run_id", "policy_id", "split_type", "scenario_id"]
    combined = combined.drop_duplicates(subset=key_cols, keep="last")
    combined = combined.sort_values(key_cols).reset_index(drop=True)
    combined = combined[RESULTS_COLUMNS]
    results_csv.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=results_csv.parent,
            prefix=f".{results_csv.name}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            combined.to_csv(output_file, index=False)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, results_csv)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return combined


def validate_benchmark_shards(
    shard_paths: list[Path],
    *,
    run_id: str,
    split_type: str,
    total_shards: int,
) -> dict[str, Any] | None:
    """Validate benchmark shard metadata and scenario coverage before merge."""
    indices: list[int] = []
    all_rows: list[pd.DataFrame] = []
    seen_sessions: set[str] = set()
    student_policies: list[dict[str, Any] | None] = []
    for shard_path in shard_paths:
        match = re.search(r"_s(\d+)of(\d+)\.csv$", shard_path.name)
        if not match:
            raise RuntimeError(f"Shard filename lacks s<index>of<total> suffix: {shard_path}")
        shard_index, shard_total = (int(match.group(1)), int(match.group(2)))
        if shard_total != total_shards:
            raise RuntimeError(
                f"Shard {shard_path.name} has total={shard_total}, expected {total_shards}"
            )
        indices.append(shard_index)

        frame = pd.read_csv(shard_path)
        all_rows.append(frame)
        if not frame.empty:
            if set(frame["run_id"].astype(str)) != {run_id}:
                raise RuntimeError(f"Shard {shard_path.name} contains mixed or wrong run_id")
            if set(frame["split_type"].astype(str)) != {split_type}:
                raise RuntimeError(f"Shard {shard_path.name} contains wrong split_type")

        manifest_path = shard_path.with_suffix(".json")
        student_policy = None
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("run_id") != run_id:
                raise RuntimeError(f"Shard manifest run_id mismatch: {manifest_path}")
            if manifest.get("total_shards") != total_shards:
                raise RuntimeError(f"Shard manifest total_shards mismatch: {manifest_path}")
            if manifest.get("shard_index") != shard_index:
                raise RuntimeError(f"Shard manifest shard_index mismatch: {manifest_path}")
            if manifest.get("split") != split_type:
                raise RuntimeError(f"Shard manifest split mismatch: {manifest_path}")
            session_id = str(manifest.get("session_id", ""))
            if not session_id:
                raise RuntimeError(f"Shard manifest missing session_id: {manifest_path}")
            if session_id in seen_sessions:
                raise RuntimeError(f"Duplicate session_id in benchmark shards: {session_id}")
            seen_sessions.add(session_id)
            student_policy = manifest.get("student_policy")
        if "ensemble" in set(frame["policy_id"]) and student_policy is None:
            raise RuntimeError(f"Ensemble shard is missing student configuration: {shard_path}")
        student_policies.append(student_policy)

    combined = pd.concat(all_rows, ignore_index=True)
    expected_count = {"proxy_6": 6, "full_30": 30}.get(split_type)
    if expected_count is not None:
        unique_scenarios = combined["scenario_id"].nunique()
        if unique_scenarios != expected_count:
            raise RuntimeError(
                f"Incomplete benchmark merge: {unique_scenarios}/{expected_count} "
                "unique scenarios."
            )
        if combined.duplicated(subset=["policy_id", "scenario_id"]).any():
            raise RuntimeError(
                "Duplicate (policy_id, scenario_id) rows found across benchmark shards."
            )

    if len(shard_paths) != total_shards:
        raise RuntimeError(
            f"Expected exactly {total_shards} shard CSVs for run_id={run_id}, "
            f"found {len(shard_paths)}."
        )
    if sorted(indices) != list(range(total_shards)):
        raise RuntimeError(
            f"Shard indices must be exactly 0..{total_shards - 1}, got {sorted(indices)}"
        )
    if any(config != student_policies[0] for config in student_policies):
        raise RuntimeError("Benchmark shards used different student configurations or code versions.")
    return student_policies[0]


def summarize_and_verify(
    df: pd.DataFrame,
    run_id: str,
    split_type: str,
    baseline_returns_path: Path = DEFAULT_BASELINE_RETURNS,
) -> dict[str, dict[str, Any]]:
    """Compute mean/median/worst per policy for run_id and verify scenario uniqueness."""
    sub = df[(df["run_id"] == run_id) & (df["split_type"] == split_type)].copy()
    if sub.empty:
        raise RuntimeError(
            f"No rows found for run_id={run_id}, split_type={split_type}"
        )

    expected_count = {"proxy_6": 6, "full_30": 30}.get(split_type)
    base_data: dict[str, dict[str, float]] = {}
    if baseline_returns_path.exists():
        with baseline_returns_path.open("r", encoding="utf-8") as f:
            base_data = json.load(f)

    summary_by_policy: dict[str, dict[str, Any]] = {}
    print(f"\n=== SUMMARY run_id={run_id} split={split_type} ===")
    for policy_id, grp in sub.groupby("policy_id"):
        unique_scenarios = grp["scenario_id"].nunique()
        if expected_count is not None and unique_scenarios != expected_count:
            raise RuntimeError(
                f"Incomplete shard merge for policy={policy_id}: "
                f"{unique_scenarios}/{expected_count} unique scenarios."
            )
        scores = grp["abs_mean_reward"].to_numpy(dtype=float)
        mean_s = float(np.mean(scores))
        median_s = float(np.median(scores))
        worst_s = float(np.max(scores))
        nan_total = int(grp["nan_count"].sum())
        avg_infer_ms = float(grp["inference_ms_per_step"].mean())

        ref_scores: dict[str, float] = {}
        if base_data:
            scen_keys = [s for s in grp["scenario_id"] if s in base_data]
            if scen_keys:
                for b_name in ("pid_water", "pid", "fixed_setpoint", "bang_bang"):
                    b_vals = [abs(base_data[k][b_name]) / 8640.0 for k in scen_keys if b_name in base_data[k]]
                    if b_vals:
                        ref_scores[b_name] = round(float(np.mean(b_vals)), 5)

        summary_by_policy[str(policy_id)] = {
            "unique_scenarios": int(unique_scenarios),
            "mean": round(mean_s, 6),
            "median": round(median_s, 6),
            "worst": round(worst_s, 6),
            "nan_count": nan_total,
            "avg_inference_ms_per_step": round(avg_infer_ms, 4),
            "reference_baselines": ref_scores,
        }
        print(
            f"  {policy_id:22s} | n={unique_scenarios:2d} | "
            f"mean={mean_s:.5f} | median={median_s:.5f} | worst={worst_s:.5f} | "
            f"nan={nan_total} | infer={avg_infer_ms:.3f}ms"
        )
        if ref_scores:
            ref_str = ", ".join(f"{k}={v:.5f}" for k, v in ref_scores.items())
            print(f"    ref baselines (8640-step): {ref_str}")

    return summary_by_policy


def run_score_leaderboard_crosscheck(
    eval_tree_dir: Path,
    policy_id: str,
    expect: int | None = None,
) -> int:
    """Invoke score_leaderboard.py on eval_tree_dir for an official metric cross-check."""
    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "score_leaderboard.py"),
        str(eval_tree_dir),
        "--policy",
        policy_id,
    ]
    if expect is not None:
        cmd.extend(["--expect", str(expect)])
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Parallel CPU benchmark & shard merger for TV2.")
    ap.add_argument("--run-id", required=True, help="Unique run_id across CSV/shards/manifest.")
    ap.add_argument(
        "--policies",
        nargs="+",
        default=["v28_reactive", "v28_lookahead"],
        help="Policy IDs to evaluate.",
    )
    ap.add_argument(
        "--student-config",
        type=Path,
        help="JSON member configuration for an explicit transfer or ensemble run.",
    )
    ap.add_argument(
        "--split",
        default="proxy_6",
        choices=["smoke", "proxy_6", "full_30", "custom"],
        help="Scenario split to evaluate.",
    )
    ap.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Optional explicit list of 'building/weather' scenarios.",
    )
    ap.add_argument(
        "--scenarios-dir",
        type=Path,
        default=DEFAULT_SCENARIOS_DIR,
        help="Directory holding scenario config.gin files.",
    )
    ap.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Steps per episode (default: 288 for smoke, 8640 otherwise).",
    )
    ap.add_argument(
        "--workers", type=int, default=4, help="Parallel worker processes (default: 4)."
    )
    ap.add_argument(
        "--fallback-workers",
        type=int,
        default=2,
        help="Fallback workers if pool fails (default: 2).",
    )
    ap.add_argument(
        "--shard-index",
        "--shard-id",
        "--shard_id",
        dest="shard_index",
        type=int,
        default=0,
        help="Global session shard index (0-based).",
    )
    ap.add_argument(
        "--total-shards",
        type=int,
        default=1,
        help="Total global session shards (e.g. 6 for the 60-building/full30 plan).",
    )
    ap.add_argument(
        "--session-id",
        "--session_id",
        "--worker-id",
        dest="session_id",
        default=None,
        help="Owner-local Kaggle session label (default: s<shard_index>).",
    )
    ap.add_argument(
        "--merge-only",
        action="store_true",
        help="Skip simulation and merge all existing shards for --run-id.",
    )
    ap.add_argument(
        "--skip-merge",
        action="store_true",
        help="Only write this session's shard CSV without merging/manifest (used on secondary session).",
    )
    ap.add_argument("--owner", default="TV2", help="Owner tag for manifest.")
    ap.add_argument(
        "--overwrite-shard",
        action="store_true",
        help="Replace this session's shard file if it already exists.",
    )
    ap.add_argument("--seed", type=int, default=0, help="Seed recorded in manifest.")
    ap.add_argument("--quota-cycle", default="cycle_1_d1_d5", help="Quota cycle tag.")
    ap.add_argument(
        "--overwrite-manifest",
        action="store_true",
        help="Overwrite manifest if exists.",
    )
    ap.add_argument(
        "--shards-dir",
        type=Path,
        default=None,
        help="Directory containing benchmark shard CSVs (default: data).",
    )
    ap.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Merged per-scenario output CSV (default: artifacts/results/per_scenario_results.csv).",
    )
    ap.add_argument(
        "--manifest-dir",
        type=Path,
        default=DEFAULT_MANIFEST_DIR,
        help="Directory for the merged run manifest (default: artifacts/manifests).",
    )
    ap.add_argument(
        "--eval-trees-dir",
        type=Path,
        default=DEFAULT_EVAL_TREES_DIR,
        help="Base directory for per-scenario summaries (default: data/eval_trees).",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    student_checkpoints = None
    student_policy = None
    if args.student_config is not None:
        if args.merge_only or args.policies not in (["transfer"], ["ensemble"]):
            parser.error("--student-config requires one transfer or ensemble policy when running.")
        student_checkpoints, student_policy = load_student_config(
            args.student_config, args.policies[0]
        )
    elif "ensemble" in args.policies and not args.merge_only:
        parser.error("The ensemble policy requires --student-config.")
    timer = RunTimer()
    if args.merge_only and args.total_shards == 1:
        merge_shards_dir = args.shards_dir if args.shards_dir is not None else DEFAULT_SHARDS_DIR
        shard_totals = set()
        for candidate in merge_shards_dir.glob(f"shard_{args.run_id}_*.csv"):
            match = re.search(r"_s\d+of(\d+)\.csv$", candidate.name)
            if match:
                shard_totals.add(int(match.group(1)))
        if len(shard_totals) == 1:
            args.total_shards = next(iter(shard_totals))

    num_steps = (
        args.steps
        if args.steps is not None
        else (288 if args.split == "smoke" else 8640)
    )
    session_id = args.session_id or f"s{args.shard_index}"
    shards_dir = args.shards_dir if args.shards_dir is not None else DEFAULT_SHARDS_DIR
    output_csv = (
        args.output_csv
        if args.output_csv is not None
        else DEFAULT_RESULTS_CSV
    )
    shard_path = build_shard_path(
        run_id=args.run_id,
        owner=args.owner,
        session_id=session_id,
        shard_index=args.shard_index,
        total_shards=args.total_shards,
        shards_dir=shards_dir,
    )
    eval_tree_dir = args.eval_trees_dir / args.run_id

    peak_ram_mb = 0.0
    if not args.merge_only:
        if shard_path.exists() and not args.overwrite_shard:
            raise FileExistsError(
                f"Shard already exists: {shard_path}. Use a new run-id or "
                "--overwrite-shard to replace it intentionally."
            )
        all_pairs = resolve_scenarios(
            split_type=args.split,
            scenarios_dir=args.scenarios_dir,
            scenarios_override=args.scenarios,
        )
        shard_pairs = select_shard(
            all_pairs, shard_index=args.shard_index, total_shards=args.total_shards
        )
        print(
            f"[Benchmark] run_id={args.run_id} | split={args.split} | steps={num_steps} | "
            f"policies={args.policies} | scenarios={len(shard_pairs)}/{len(all_pairs)} | "
            f"workers={args.workers}"
        )
        tasks = [
            {
                "run_id": args.run_id,
                "policy_id": p_id,
                "split_type": args.split,
                "building_id": b_id,
                "weather": w_name,
                "scenarios_dir": str(args.scenarios_dir),
                "num_steps": num_steps,
                "eval_tree_dir": str(eval_tree_dir),
                "student_checkpoints": student_checkpoints,
                "student_policy": student_policy,
            }
            for p_id in args.policies
            for (b_id, w_name) in shard_pairs
        ]
        rows = run_tasks_parallel(
            tasks, workers=args.workers, fallback_workers=args.fallback_workers
        )
        if rows:
            peak_ram_mb = max(float(r.get("peak_ram_mb", 0.0)) for r in rows)
        write_shard_csv(rows, shard_path, overwrite=args.overwrite_shard)
        write_shard_manifest(
            rows,
            shard_path,
            owner=args.owner,
            session_id=session_id,
            shard_index=args.shard_index,
            total_shards=args.total_shards,
            run_id=args.run_id,
            split_type=args.split,
            overwrite=args.overwrite_shard,
            student_policy=student_policy,
        )
        print(f"[Benchmark] Wrote shard CSV: {shard_path} ({len(rows)} rows)")

    if args.skip_merge:
        return 0

    shard_paths = sorted(shards_dir.glob(f"shard_{args.run_id}_*.csv"))
    shard_frames = [
        pd.read_csv(path)
        for path in shard_paths
        if path.exists() and path.stat().st_size > 0
    ]
    if not shard_frames:
        raise RuntimeError(f"No non-empty shard files found for run_id={args.run_id}")
    student_policy = validate_benchmark_shards(
        shard_paths,
        run_id=args.run_id,
        split_type=args.split,
        total_shards=args.total_shards,
    )
    incoming_df = pd.concat(shard_frames, ignore_index=True)
    if student_policy is not None:
        if set(incoming_df["policy_id"]) != {student_policy["policy_id"]}:
            raise RuntimeError("Shard policy IDs do not match their student configuration.")
        if not incoming_df["total_steps"].eq(num_steps).all():
            raise RuntimeError("Student benchmark shards were run with different episode lengths.")
    incoming_summary = summarize_and_verify(
        incoming_df, run_id=args.run_id, split_type=args.split
    )
    missing_policies = set(args.policies) - set(incoming_summary)
    if missing_policies:
        raise RuntimeError(
            f"No shard results found for requested policies: {sorted(missing_policies)}"
        )

    merged_df = upsert_per_scenario_results(shard_paths, output_csv)
    print(f"[Benchmark] Upserted shards into {output_csv}")

    summary_by_policy = summarize_and_verify(
        merged_df, run_id=args.run_id, split_type=args.split
    )

    if num_steps == 8640 and eval_tree_dir.exists():
        expect = 6 if args.split == "proxy_6" else (30 if args.split == "full_30" else None)
        for p_id in args.policies:
            return_code = run_score_leaderboard_crosscheck(
                eval_tree_dir, p_id, expect=expect
            )
            if return_code != 0:
                raise RuntimeError(
                    f"score_leaderboard.py cross-check failed for {p_id} "
                    f"with exit code {return_code}."
                )

    sub = merged_df[
        (merged_df["run_id"] == args.run_id) & (merged_df["split_type"] == args.split)
    ]
    building_ids = sorted(sub["building_id"].astype(str).unique().tolist())
    scenario_ids = sorted(sub["scenario_id"].astype(str).unique().tolist())
    manifest_split = (
        "smoke_test"
        if args.split == "smoke"
        else ("val" if set(building_ids).issubset(VAL_BUILDING_IDS) else "train")
    )

    manifest_cfg = {
        "owner": args.owner,
        "task": f"benchmark_{args.split}",
        "seed": args.seed,
        "split": manifest_split,
        "quota_cycle": args.quota_cycle,
        "device": "cpu",
        "teacher_version": ",".join(args.policies),
        "model_version": "none",
        "split_type": args.split,
        "steps_per_episode": num_steps,
        "workers": args.workers,
        "total_shards": args.total_shards,
    }
    if student_policy is not None:
        manifest_cfg["student_policy"] = student_policy
    if not args.merge_only:
        manifest_cfg.update({"session_id": session_id, "shard_index": args.shard_index})
    manifest_stats = {
        "split": manifest_split,
        "building_ids": building_ids,
        "scenario_ids": scenario_ids,
        "total_episodes": int(len(sub)),
        "total_steps": int(sub["total_steps"].sum()),
        "wall_time_minutes": timer.elapsed_minutes(),
        "metrics": {
            "summary_by_policy": summary_by_policy,
            "runtime_profile": {
                "cpu_count": os.cpu_count(),
                "num_workers": args.workers,
                "peak_ram_mb": peak_ram_mb,
                "nan_count": int(sub["nan_count"].sum()),
                "avg_inference_ms_per_step": round(
                    float(sub["inference_ms_per_step"].mean()), 4
                ),
            },
        },
    }
    save_manifest(
        run_id=args.run_id,
        config=manifest_cfg,
        stats=manifest_stats,
        out_dir=args.manifest_dir,
        overwrite=args.overwrite_manifest,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
