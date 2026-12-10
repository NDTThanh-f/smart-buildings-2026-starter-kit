#!/usr/bin/env python3
"""Collect sharded, multi-teacher rollout episodes for supervised training."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.manifest import RunTimer, save_manifest
from src.utils.sharding import select_shard

DEFAULT_SCENARIOS_DIR = Path("data/synthetic_scenarios")
DEFAULT_OUTPUT_DIR = Path("data/rollouts")
DEFAULT_SCENARIO_INDEX = DEFAULT_SCENARIOS_DIR / "synthetic_set.yaml"
BC_ARCHIVE_SCHEMA_VERSION = 1
DAGGER_ARCHIVE_SCHEMA_VERSION = 2
PARSER_METADATA_KEYS = (
    "n_continuous_action",
    "n_discrete_action",
    "observation_field_names",
    "temp_indices",
    "pressure_indices",
    "recirculation_indices",
    "water_indices",
    "zone_action_indices",
    "ahu_zone_assignments",
    "zone_map",
    "observation_normalization_metadata",
    "action_normalization_metadata",
)


def load_scenario_pairs(index_path: Path) -> list[tuple[str, str]]:
    """Load and validate the generated scenario list used by all rollout sessions."""
    if not index_path.is_file():
        raise FileNotFoundError(f"Synthetic scenario index not found: {index_path}")
    with index_path.open("r", encoding="utf-8") as index_file:
        payload = yaml.safe_load(index_file)
    if not isinstance(payload, dict) or not isinstance(payload.get("scenarios"), list):
        raise TypeError(f"Invalid synthetic scenario index: {index_path}")

    pairs: list[tuple[str, str]] = []
    for record in payload["scenarios"]:
        if not isinstance(record, dict):
            raise TypeError(f"Invalid scenario entry in {index_path}: {record!r}")
        building_id = record.get("building")
        weather = record.get("weather")
        if (
            not isinstance(building_id, str)
            or not building_id.strip()
            or Path(building_id).name != building_id
            or building_id in {".", ".."}
            or not isinstance(weather, str)
            or not weather.strip()
            or Path(weather).name != weather
            or weather in {".", ".."}
        ):
            raise ValueError(
                f"Scenario entries need string building/weather values: {record!r}"
            )
        pairs.append((building_id, weather))
    if not pairs:
        raise ValueError(f"Synthetic scenario index is empty: {index_path}")
    if len(set(pairs)) != len(pairs):
        raise ValueError(
            f"Synthetic scenario index contains duplicate pairs: {index_path}"
        )
    return pairs


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(
        f"Cannot serialize rollout metadata value of type {type(value).__name__}"
    )


def _collect_scenario(task: dict[str, Any]) -> dict[str, Any]:
    """Collect one complete episode and retain exactly the observations/actions used."""
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
        validate_action,
    )
    from smart_buildings.smart_control.utils.scenario_generator import SimulationTracker
    from src.policies.multi_teacher_oracle import MultiTeacherOracle

    scenario_dir = Path(task["scenarios_dir"]) / task["building_id"] / task["weather"]
    config_path = scenario_dir / "config.gin"
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing scenario config.gin: {config_path}")

    env = load_hybrid_environment(config_path)
    env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    tracker = SimulationTracker(env, vmin=280, vmax=310, capture_snapshots=False)
    metadata = create_building_meta_data(env, scenario_dir)
    action_spec = env.action_spec()
    policy = MultiTeacherOracle(metadata, action_spec)

    tracker.reset()
    observations: list[np.ndarray] = []
    continuous_actions: list[np.ndarray] = []
    discrete_actions: list[np.ndarray] = []
    rewards: list[float] = []
    selected_teachers: list[str] = []
    num_steps = int(task["steps"])

    obs = tracker.last_obs
    for step_index in range(num_steps):
        if not np.all(np.isfinite(obs)):
            raise ValueError(
                f"Non-finite observation in {task['building_id']}/{task['weather']} "
                f"at step {step_index}."
            )
        raw_action, info = policy.get_action_with_info(obs)
        action = validate_action(raw_action, action_spec)
        if not np.all(np.isfinite(action["continuous_action"])) or not np.all(
            np.isfinite(action["discrete_action"])
        ):
            raise ValueError(
                f"Non-finite action in {task['building_id']}/{task['weather']} "
                f"at step {step_index}."
            )
        action["continuous_action"] = np.clip(
            action["continuous_action"], -1.0, 1.0
        ).astype(np.float32)
        action["discrete_action"] = np.clip(action["discrete_action"], 0, 1).astype(
            np.int32
        )

        observations.append(np.asarray(obs, dtype=np.float32).copy())
        continuous_actions.append(action["continuous_action"].copy())
        discrete_actions.append(action["discrete_action"].copy())
        selected_teachers.append(str(info["selected_teacher"]))

        obs, reward, terminated, truncated, _ = tracker.step(action)
        reward_value = float(reward)
        if not np.isfinite(reward_value):
            raise ValueError(
                f"Non-finite reward in {task['building_id']}/{task['weather']} "
                f"at step {step_index}."
            )
        rewards.append(reward_value)
        if terminated or truncated:
            break

    if len(rewards) != num_steps:
        raise RuntimeError(
            f"Incomplete episode {task['building_id']}/{task['weather']}: "
            f"{len(rewards)}/{num_steps} steps."
        )

    parser_metadata = {key: _jsonable(metadata[key]) for key in PARSER_METADATA_KEYS}
    return {
        "scenario_id": f"{task['building_id']}/{task['weather']}",
        "building_id": task["building_id"],
        "weather": task["weather"],
        "steps": len(rewards),
        "total_reward": float(sum(rewards)),
        "selected_teacher_counts": dict(Counter(selected_teachers)),
        "parser_metadata": parser_metadata,
        "observations": np.stack(observations),
        "continuous_actions": np.stack(continuous_actions),
        "discrete_actions": np.stack(discrete_actions),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "selected_teachers": np.asarray(selected_teachers, dtype="U16"),
    }


def _collect_shard(
    scenarios_dir: Path,
    shard_pairs: list[tuple[str, str]],
    steps: int,
    workers: int,
    fallback_workers: int,
) -> list[dict[str, Any]]:
    tasks = [
        {
            "scenarios_dir": str(scenarios_dir),
            "building_id": building_id,
            "weather": weather,
            "steps": steps,
        }
        for building_id, weather in shard_pairs
    ]

    def run_pool(max_workers: int) -> list[dict[str, Any]]:
        if max_workers == 1 or len(tasks) == 1:
            return [_collect_scenario(task) for task in tasks]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(max_workers, len(tasks))
        ) as executor:
            return list(executor.map(_collect_scenario, tasks))

    try:
        return run_pool(workers)
    except Exception as exc:
        if not 1 <= fallback_workers < workers:
            raise
        print(
            f"[Rollout] Pool with {workers} workers failed ({exc}); "
            f"retrying the complete shard with {fallback_workers} workers."
        )
        return run_pool(fallback_workers)


def _write_archive(
    output_path: Path,
    payload: dict[str, Any],
    overwrite: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        try:
            output_file = output_path.open("xb")
        except FileExistsError as exc:
            raise FileExistsError(
                f"Rollout archive already exists: {output_path}. "
                "Use a new run-id or --overwrite to replace it intentionally."
            ) from exc
        try:
            with output_file:
                np.savez_compressed(output_file, **payload)
        except Exception:
            output_path.unlink(missing_ok=True)
            raise
        return

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=output_path.parent,
            prefix=f".{output_path.stem}.",
            suffix=".tmp",
            delete=False,
        ) as output_file:
            temporary_path = Path(output_file.name)
            np.savez_compressed(output_file, **payload)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _build_archive_payload(
    episodes: list[dict[str, Any]],
    run_id: str,
    owner: str,
    session_id: str,
    shard_index: int,
    total_shards: int,
    steps_per_episode: int,
    *,
    schema_version: int = BC_ARCHIVE_SCHEMA_VERSION,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": np.asarray(schema_version, dtype=np.int32),
        "run_id": np.asarray(run_id),
        "owner": np.asarray(owner),
        "session_id": np.asarray(session_id),
        "shard_index": np.asarray(shard_index, dtype=np.int32),
        "total_shards": np.asarray(total_shards, dtype=np.int32),
        "steps_per_episode": np.asarray(steps_per_episode, dtype=np.int32),
        "episodes_json": np.asarray(
            json.dumps(
                [
                    {
                        "scenario_id": episode["scenario_id"],
                        "building_id": episode["building_id"],
                        "weather": episode["weather"],
                        "steps": episode["steps"],
                        "total_reward": episode["total_reward"],
                        "selected_teacher_counts": episode["selected_teacher_counts"],
                        "parser_metadata": episode["parser_metadata"],
                    }
                    for episode in episodes
                ],
                ensure_ascii=False,
                allow_nan=False,
            )
        ),
    }
    array_keys = (
        "observations",
        "continuous_actions",
        "discrete_actions",
        "rewards",
        "selected_teachers",
    )
    if schema_version == DAGGER_ARCHIVE_SCHEMA_VERSION:
        array_keys += ("executed_continuous_actions", "executed_discrete_actions")
    for episode_index, episode in enumerate(episodes):
        prefix = f"episode_{episode_index:03d}_"
        for key in array_keys:
            payload[prefix + key] = episode[key]
    return payload


def build_output_stem(
    run_id: str,
    owner: str,
    session_id: str,
    shard_index: int,
    total_shards: int,
) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", run_id) or run_id.endswith(
        "."
    ):
        raise ValueError(
            "run_id must be a filesystem-safe identifier of at most 64 characters."
        )
    if owner not in {"TV1", "TV2"}:
        raise ValueError("owner must be TV1 or TV2.")
    if not re.fullmatch(r"[A-Za-z0-9-]+", session_id):
        raise ValueError(
            "session_id must contain only letters, digits, and hyphens "
            "(for example k0-20261204-1105)."
        )
    if total_shards <= 0 or not 0 <= shard_index < total_shards:
        raise ValueError(
            f"shard_index must be in [0, {total_shards - 1}], got {shard_index}"
        )
    return f"rollout_{run_id}_{session_id}_s{shard_index}of{total_shards}"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Collect one deterministic shard of multi-teacher rollouts."
    )
    parser.add_argument(
        "--run-id", required=True, help="Shared rollout run identifier."
    )
    parser.add_argument("--owner", required=True, choices=["TV1", "TV2"])
    parser.add_argument(
        "--session-id",
        "--session_id",
        required=True,
        help="Owner-local Kaggle notebook session label.",
    )
    parser.add_argument(
        "--shard-index",
        "--shard-id",
        "--shard_id",
        required=True,
        type=int,
        help="Global shard index across both owners (0-based).",
    )
    parser.add_argument("--total-shards", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fallback-workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8640)
    parser.add_argument("--expected-buildings", type=int, default=60)
    parser.add_argument("--expected-scenarios", type=int, default=60)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quota-cycle", default="cycle_1_d1_d5")
    parser.add_argument("--scenario-index", type=Path, default=DEFAULT_SCENARIO_INDEX)
    parser.add_argument("--scenarios-dir", type=Path, default=DEFAULT_SCENARIOS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.total_shards <= 0:
        raise ValueError("total_shards must be >= 1.")
    if args.workers < 1:
        raise ValueError("workers must be >= 1.")
    if args.fallback_workers < 1:
        raise ValueError("fallback_workers must be >= 1.")
    fallback_workers = min(args.fallback_workers, args.workers)
    if args.steps <= 0:
        raise ValueError("steps must be >= 1.")

    timer = RunTimer()
    all_pairs = load_scenario_pairs(args.scenario_index)
    building_ids_in_index = {building_id for building_id, _ in all_pairs}
    if (
        len(building_ids_in_index) != args.expected_buildings
        or len(all_pairs) != args.expected_scenarios
    ):
        raise ValueError(
            "Synthetic index count mismatch: "
            f"{len(building_ids_in_index)} buildings/{len(all_pairs)} scenarios; "
            f"expected {args.expected_buildings}/{args.expected_scenarios}."
        )
    shard_pairs = select_shard(
        all_pairs, shard_index=args.shard_index, total_shards=args.total_shards
    )
    if not shard_pairs:
        raise RuntimeError(
            f"Shard {args.shard_index}/{args.total_shards} has no scenarios "
            f"from the {len(all_pairs)}-scenario index."
        )

    from src.utils.generate_synthetic_envs import audit_training_buildings

    audit_training_buildings(sorted(building_ids_in_index))

    output_stem = build_output_stem(
        run_id=args.run_id,
        owner=args.owner,
        session_id=args.session_id,
        shard_index=args.shard_index,
        total_shards=args.total_shards,
    )
    output_path = args.output_dir / f"{output_stem}.npz"
    manifest_path = args.output_dir / f"{output_stem}.json"
    if not args.overwrite:
        existing_outputs = [
            path for path in (output_path, manifest_path) if path.exists()
        ]
        if existing_outputs:
            raise FileExistsError(
                f"Rollout output already exists: {existing_outputs}. "
                "Use a new run-id or --overwrite to replace it intentionally."
            )

    print(
        f"[Rollout] run_id={args.run_id} | owner={args.owner} | "
        f"session={args.session_id} | shard={args.shard_index}/{args.total_shards} | "
        f"scenarios={len(shard_pairs)}/{len(all_pairs)} | workers={args.workers}"
    )
    episodes = _collect_shard(
        scenarios_dir=args.scenarios_dir,
        shard_pairs=shard_pairs,
        steps=args.steps,
        workers=args.workers,
        fallback_workers=fallback_workers,
    )
    payload = _build_archive_payload(
        episodes=episodes,
        run_id=args.run_id,
        owner=args.owner,
        session_id=args.session_id,
        shard_index=args.shard_index,
        total_shards=args.total_shards,
        steps_per_episode=args.steps,
    )
    _write_archive(output_path, payload, overwrite=args.overwrite)

    building_ids = sorted({episode["building_id"] for episode in episodes})
    scenario_ids = sorted(episode["scenario_id"] for episode in episodes)
    teacher_counts: Counter[str] = Counter()
    for episode in episodes:
        teacher_counts.update(episode["selected_teacher_counts"])
    manifest_path = save_manifest(
        run_id=output_stem,
        config={
            "owner": args.owner,
            "task": "collect_multiteacher_rollout",
            "seed": args.seed,
            "split": "train",
            "quota_cycle": args.quota_cycle,
            "device": "cpu",
            "teacher_version": "multi_teacher_oracle",
            "model_version": "none",
            "parent_run_id": args.run_id,
            "session_id": args.session_id,
            "shard_index": args.shard_index,
            "total_shards": args.total_shards,
            "rollout_archive": str(output_path),
            "feature_schema_version": "raw_observation_action_v1",
        },
        stats={
            "split": "train",
            "building_ids": building_ids,
            "scenario_ids": scenario_ids,
            "total_episodes": len(episodes),
            "total_steps": sum(episode["steps"] for episode in episodes),
            "wall_time_minutes": timer.elapsed_minutes(),
            "metrics": {
                "steps_per_episode": args.steps,
                "selected_teacher_counts": dict(teacher_counts),
                "mean_total_reward": float(
                    np.mean([episode["total_reward"] for episode in episodes])
                ),
            },
        },
        out_dir=args.output_dir,
        overwrite=args.overwrite,
    )
    print(f"[Rollout] Wrote {output_path}")
    print(f"[Rollout] Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    raise SystemExit(main())
