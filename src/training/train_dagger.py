#!/usr/bin/env python3
"""DAgger rollout collection and fine-tuning entry point (TV1 & TV2)."""

from __future__ import annotations

import argparse
import concurrent.futures
import os
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.collect_multiteacher_data import (
    DAGGER_ARCHIVE_SCHEMA_VERSION,
    DEFAULT_SCENARIO_INDEX,
    DEFAULT_SCENARIOS_DIR,
    PARSER_METADATA_KEYS,
    _build_archive_payload,
    _jsonable,
    _write_archive,
    load_scenario_pairs,
)
from src.utils.manifest import VALID_QUOTA_CYCLES, RunTimer, save_manifest
from src.utils.sharding import select_shard

DEFAULT_BETA_SCHEDULE = {1: 0.5, 2: 0.2, 3: 0.0}
DEFAULT_DAGGER_DIR = Path("data/dagger")


def default_beta_for_round(round_index: int) -> float:
    """Return the default teacher-mixing probability beta for a DAgger round."""
    if round_index <= 0:
        raise ValueError("DAgger round_index must be positive.")
    return float(DEFAULT_BETA_SCHEDULE.get(round_index, 0.0))


def _select_dagger_scenarios(
    pairs: list[tuple[str, str]],
    max_scenarios: int,
    seed: int,
    round_index: int,
    priority_weathers: Sequence[str] | None = None,
    required_scenarios: Sequence[str] | None = None,
) -> list[tuple[str, str]]:
    if max_scenarios <= 0:
        raise ValueError("max_scenarios must be positive.")
    if round_index <= 0:
        raise ValueError("round_index must be positive.")
    if len(set(pairs)) != len(pairs):
        raise ValueError("Scenario pairs must be unique.")

    pair_set = set(pairs)
    chosen: list[tuple[str, str]] = []
    missing_required: list[str] = []
    for scenario_id in required_scenarios or ():
        if not isinstance(scenario_id, str) or scenario_id.count("/") != 1:
            raise ValueError(
                f"Invalid required scenario {scenario_id!r}; "
                "expected 'building_id/weather'."
            )
        building_id, weather = scenario_id.split("/", 1)
        pair = (building_id, weather)
        if not building_id or not weather:
            raise ValueError(
                f"Invalid required scenario {scenario_id!r}; "
                "expected 'building_id/weather'."
            )
        if pair not in pair_set:
            missing_required.append(scenario_id)
        elif pair not in chosen:
            chosen.append(pair)
    if missing_required:
        raise ValueError(
            "Required DAgger scenarios were not found in the scenario index: "
            f"{missing_required}."
        )
    if len(chosen) > max_scenarios:
        raise ValueError(
            f"{len(chosen)} required scenarios exceed max_scenarios={max_scenarios}."
        )
    prefixes = tuple(weather.strip().lower() for weather in (priority_weathers or ()))
    if any(not prefix for prefix in prefixes):
        raise ValueError("priority_weathers entries must be non-empty.")

    if len(pairs) <= max_scenarios:
        return sorted(pair_set)

    rng = np.random.default_rng(seed + round_index * 1009)
    if prefixes:
        priority_pool = [
            pair
            for pair in pairs
            if pair not in chosen and pair[1].lower().startswith(prefixes)
        ]
        priority_target = max(1, max_scenarios // 2)
        priority_count = min(len(priority_pool), max(0, priority_target - len(chosen)))
        if priority_count:
            indices = rng.choice(
                len(priority_pool), size=priority_count, replace=False
            ).tolist()
            chosen.extend(priority_pool[index] for index in indices)

    remaining_pool = [pair for pair in pairs if pair not in chosen]
    remaining_count = min(len(remaining_pool), max_scenarios - len(chosen))
    if remaining_count:
        indices = rng.choice(
            len(remaining_pool), size=remaining_count, replace=False
        ).tolist()
        chosen.extend(remaining_pool[index] for index in indices)
    return sorted(chosen)


def _init_worker() -> None:
    import torch

    torch.set_num_threads(1)


def _clip_action(
    raw_action: dict[str, Any], action_spec: Any, validate_fn: Any
) -> dict[str, np.ndarray]:
    validated = validate_fn(raw_action, action_spec)
    continuous = np.asarray(validated["continuous_action"], dtype=np.float32)
    discrete = np.asarray(validated["discrete_action"], dtype=np.int32)
    if not np.all(np.isfinite(continuous)) or not np.all(np.isfinite(discrete)):
        raise ValueError("Policy produced non-finite actions during DAgger rollout.")
    return {
        "continuous_action": np.clip(continuous, -1.0, 1.0).astype(np.float32),
        "discrete_action": np.clip(discrete, 0, 1).astype(np.int32),
    }


def _collect_dagger_scenario(task: dict[str, Any]) -> dict[str, Any]:
    """Roll out student+teacher with mixing beta; always record teacher labels."""
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    os.environ["SMART_BUILDINGS_STUDENT_CHECKPOINT"] = str(task["checkpoint"])
    os.environ["SMART_BUILDINGS_STUDENT_DEVICE"] = str(
        task.get("student_device", "cpu")
    )

    from smart_buildings.baselines.transfer_policy import TransferPolicy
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
    teacher = MultiTeacherOracle(metadata, action_spec)
    student = TransferPolicy(metadata, action_spec)

    beta = float(task["beta"])
    rng = np.random.default_rng(int(task["episode_seed"]))
    num_steps = int(task["steps"])

    tracker.reset()
    observations: list[np.ndarray] = []
    continuous_actions: list[np.ndarray] = []
    discrete_actions: list[np.ndarray] = []
    executed_continuous_actions: list[np.ndarray] = []
    executed_discrete_actions: list[np.ndarray] = []
    rewards: list[float] = []
    selected_teachers: list[str] = []
    teacher_exec_steps = 0

    obs = tracker.last_obs
    for step_index in range(num_steps):
        if not np.all(np.isfinite(obs)):
            raise ValueError(
                f"Non-finite observation in {task['building_id']}/{task['weather']} "
                f"at step {step_index}."
            )
        raw_teacher, info = teacher.get_action_with_info(obs)
        teacher_action = _clip_action(raw_teacher, action_spec, validate_action)
        student_action = _clip_action(
            student.get_action(obs), action_spec, validate_action
        )

        use_teacher = bool(rng.random() < beta)
        exec_action = teacher_action if use_teacher else student_action
        if use_teacher:
            teacher_exec_steps += 1
        student.record_executed_action(exec_action)
        teacher.record_executed_action(obs, exec_action, from_teacher=use_teacher)

        observations.append(np.asarray(obs, dtype=np.float32).copy())
        continuous_actions.append(teacher_action["continuous_action"].copy())
        discrete_actions.append(teacher_action["discrete_action"].copy())
        executed_continuous_actions.append(exec_action["continuous_action"].copy())
        executed_discrete_actions.append(exec_action["discrete_action"].copy())
        selected_teachers.append(str(info["selected_teacher"]))

        obs, reward, terminated, truncated, _ = tracker.step(exec_action)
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
            f"Incomplete DAgger episode {task['building_id']}/{task['weather']}: "
            f"{len(rewards)}/{num_steps} steps."
        )

    parser_metadata = {key: _jsonable(metadata[key]) for key in PARSER_METADATA_KEYS}
    return {
        "scenario_id": f"{task['building_id']}/{task['weather']}",
        "building_id": task["building_id"],
        "weather": task["weather"],
        "steps": len(rewards),
        "total_reward": float(sum(rewards)),
        "teacher_exec_fraction": float(teacher_exec_steps / len(rewards)),
        "selected_teacher_counts": dict(Counter(selected_teachers)),
        "parser_metadata": parser_metadata,
        "observations": np.stack(observations),
        "continuous_actions": np.stack(continuous_actions),
        "discrete_actions": np.stack(discrete_actions),
        "executed_continuous_actions": np.stack(executed_continuous_actions),
        "executed_discrete_actions": np.stack(executed_discrete_actions),
        "rewards": np.asarray(rewards, dtype=np.float32),
        "selected_teachers": np.asarray(selected_teachers, dtype="U16"),
    }


def _collect_shard(
    scenarios_dir: Path,
    shard_pairs: list[tuple[str, str]],
    checkpoint: Path,
    beta: float,
    seed: int,
    steps: int,
    workers: int,
    fallback_workers: int,
) -> list[dict[str, Any]]:
    tasks = [
        {
            "scenarios_dir": str(scenarios_dir),
            "building_id": building_id,
            "weather": weather,
            "checkpoint": str(checkpoint),
            "beta": beta,
            "episode_seed": seed + index,
            "steps": steps,
        }
        for index, (building_id, weather) in enumerate(shard_pairs)
    ]

    def run_pool(max_workers: int) -> list[dict[str, Any]]:
        if max_workers == 1 or len(tasks) == 1:
            return [_collect_dagger_scenario(task) for task in tasks]
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=min(max_workers, len(tasks)),
            initializer=_init_worker,
        ) as executor:
            return list(executor.map(_collect_dagger_scenario, tasks))

    try:
        return run_pool(workers)
    except Exception as exc:
        if not 1 <= fallback_workers < workers:
            raise
        print(
            f"[DAgger] Pool with {workers} workers failed ({exc}); "
            f"retrying shard with {fallback_workers} workers.",
            flush=True,
        )
        return run_pool(fallback_workers)


def run_collect(args: argparse.Namespace) -> Path:
    timer = RunTimer()
    if not re.fullmatch(r"[a-z0-9_]+", args.run_id):
        raise ValueError("run_id must contain only lowercase letters, digits, and '_'.")
    if not re.fullmatch(r"[a-zA-Z0-9-]+", args.session_id):
        raise ValueError("session_id must contain only letters, digits, or '-'.")
    if args.round <= 0:
        raise ValueError("--round must be positive.")
    if not 0.0 <= args.beta <= 1.0:
        raise ValueError("--beta must be in [0, 1].")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Student checkpoint not found: {args.checkpoint}")

    all_pairs = load_scenario_pairs(args.scenario_index)
    selected_pairs = _select_dagger_scenarios(
        all_pairs,
        max_scenarios=args.max_scenarios,
        seed=args.seed,
        round_index=args.round,
        priority_weathers=args.priority_weathers,
        required_scenarios=args.required_scenarios,
    )
    print(
        f"[DAgger] Selected {len(selected_pairs)} scenarios: "
        f"{[f'{building}/{weather}' for building, weather in selected_pairs]}",
        flush=True,
    )
    shard_pairs = select_shard(selected_pairs, args.shard_index, args.total_shards)
    if not shard_pairs:
        raise ValueError(
            f"Shard {args.shard_index}/{args.total_shards} has no scenarios."
        )

    round_run_id = (
        args.run_id
        if args.run_id.endswith(f"_r{args.round}")
        else f"{args.run_id}_r{args.round}"
    )
    output_dir = args.output_dir or (
        Path("data") / args.owner.lower() / "dagger" / f"r{args.round}"
    )
    archive_path = (
        output_dir
        / f"dagger_{round_run_id}_{args.owner.lower()}_{args.session_id}_s{args.shard_index}of{args.total_shards}.npz"
    )
    episodes = _collect_shard(
        scenarios_dir=args.scenarios_dir,
        shard_pairs=shard_pairs,
        checkpoint=args.checkpoint.resolve(),
        beta=args.beta,
        seed=args.seed + args.round * 10000 + args.shard_index * 100,
        steps=args.steps,
        workers=args.workers,
        fallback_workers=args.fallback_workers,
    )

    payload = _build_archive_payload(
        episodes=episodes,
        run_id=round_run_id,
        owner=args.owner.lower(),
        session_id=args.session_id,
        shard_index=args.shard_index,
        total_shards=args.total_shards,
        steps_per_episode=args.steps,
        schema_version=DAGGER_ARCHIVE_SCHEMA_VERSION,
    )
    _write_archive(archive_path, payload, overwrite=args.overwrite)

    from src.utils.generate_synthetic_envs import audit_training_buildings

    audit_training_buildings(sorted({building_id for building_id, _ in selected_pairs}))

    manifest_path = save_manifest(
        run_id=archive_path.stem,
        config={
            "owner": args.owner.lower(),
            "task": "dagger_collect",
            "stage": "dagger",
            "round": args.round,
            "beta": args.beta,
            "seed": args.seed,
            "split": "train",
            "quota_cycle": args.quota_cycle,
            "teacher_version": "multi_teacher_oracle",
            "feature_schema_version": "raw_observation_action_v2",
            "init_checkpoint": str(args.checkpoint),
            "shard_index": args.shard_index,
            "total_shards": args.total_shards,
            "session_id": args.session_id,
        },
        stats={
            "split": "train",
            "building_ids": sorted({ep["building_id"] for ep in episodes}),
            "scenario_ids": [ep["scenario_id"] for ep in episodes],
            "total_episodes": len(episodes),
            "total_steps": sum(int(ep["steps"]) for ep in episodes),
            "wall_time_minutes": timer.elapsed_minutes(),
            "metrics": {
                "mean_teacher_exec_fraction": float(
                    np.mean([ep["teacher_exec_fraction"] for ep in episodes])
                ),
                "mean_episode_reward": float(
                    np.mean([ep["total_reward"] for ep in episodes])
                ),
            },
        },
        out_dir=output_dir,
        overwrite=args.overwrite,
    )
    print(f"[DAgger] Saved shard archive: {archive_path}", flush=True)
    print(f"[DAgger] Saved shard manifest: {manifest_path}", flush=True)
    return archive_path


def run_train(args: argparse.Namespace) -> Path:
    import torch

    from src.training.train_distill import _load_checkpoint
    from src.training.train_distill import train as train_distill

    if not re.fullmatch(r"[a-z0-9_]+", args.run_id):
        raise ValueError("run_id must contain only lowercase letters, digits, and '_'.")
    if args.round <= 0:
        raise ValueError("--round must be positive.")
    if args.init_checkpoint is not None and args.resume_from is not None:
        raise ValueError("Use either --init-checkpoint or --resume-from, not both.")

    round_run_id = (
        args.run_id
        if args.run_id.endswith(f"_r{args.round}")
        else f"{args.run_id}_r{args.round}"
    )
    resolved_owner = (args.owner or "tv2").lower()
    resolved_seed = 17 if args.seed is None else int(args.seed)
    if args.config is not None:
        if not args.config.is_file():
            raise FileNotFoundError(f"Training config not found: {args.config}")
        with args.config.open("r", encoding="utf-8") as config_file:
            config = yaml.safe_load(config_file)
        if not isinstance(config, dict):
            raise TypeError("Training config must contain a YAML mapping.")
    else:
        config = {
            "owner": resolved_owner,
            "seed": resolved_seed,
            "quota_cycle": "cycle_2_d6_d10",
            "data": {"history_size": 16},
            "model": {},
            "training": {
                "epochs": 5,
                "batch_size": 256,
                "learning_rate": 1e-4,
                "weight_decay": 1e-4,
                "use_amp": True,
                "gradient_clip": 1.0,
                "physics_loss_weight": 0.1,
                "validation_fraction": 0.1,
                "overfit_gate": {
                    "batch_size": 32,
                    "steps": 100,
                    "minimum_improvement": 0.8,
                },
            },
            "manifest_dir": "artifacts/manifests",
        }

    if args.init_checkpoint is not None:
        ckpt = _load_checkpoint(args.init_checkpoint, torch.device("cpu"))
        if isinstance(ckpt.get("model_config"), dict):
            config["model"] = dict(ckpt["model_config"])
        feature_spec = ckpt.get("feature_spec")
        if isinstance(feature_spec, dict) and "history_size" in feature_spec:
            config.setdefault("data", {})["history_size"] = int(
                feature_spec["history_size"]
            )

    if args.owner is not None:
        config["owner"] = args.owner.lower()
    if args.seed is not None:
        config["seed"] = int(args.seed)
    config.setdefault("owner", "tv2")
    config.setdefault("seed", 17)
    training_cfg = config.setdefault("training", {})
    if args.epochs is not None:
        training_cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        training_cfg["batch_size"] = int(args.batch_size)
    if args.learning_rate is not None:
        training_cfg["learning_rate"] = float(args.learning_rate)
    if args.num_workers is not None:
        training_cfg["num_workers"] = int(args.num_workers)
    if args.no_amp:
        training_cfg["use_amp"] = False

    output_dir = args.output_dir or (Path("checkpoints") / round_run_id)
    dataset_paths = [Path(path) for path in args.dataset_paths]
    return train_distill(
        config=config,
        run_id=round_run_id,
        dataset_path=dataset_paths,
        output_dir=output_dir,
        device_name=args.device,
        resume_from=args.resume_from,
        overwrite=args.overwrite,
        init_checkpoint_path=args.init_checkpoint,
        stage="dagger",
        round_index=args.round,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    collect_parser = subparsers.add_parser(
        "collect", help="Collect sharded DAgger rollout episodes on CPU."
    )
    collect_parser.add_argument("--run-id", required=True)
    collect_parser.add_argument("--round", type=int, required=True)
    collect_parser.add_argument("--beta", type=float, default=None)
    collect_parser.add_argument("--checkpoint", type=Path, required=True)
    collect_parser.add_argument("--owner", default="tv2")
    collect_parser.add_argument("--session-id", required=True)
    collect_parser.add_argument("--shard-index", type=int, required=True)
    collect_parser.add_argument("--total-shards", type=int, default=4)
    collect_parser.add_argument(
        "--scenarios-dir", type=Path, default=DEFAULT_SCENARIOS_DIR
    )
    collect_parser.add_argument(
        "--scenario-index", type=Path, default=DEFAULT_SCENARIO_INDEX
    )
    collect_parser.add_argument("--max-scenarios", type=int, default=16)
    collect_parser.add_argument(
        "--priority-weathers",
        nargs="*",
        default=["fairbanks"],
        help="Weather ID prefixes to include preferentially.",
    )
    collect_parser.add_argument(
        "--required-scenarios",
        nargs="*",
        default=[],
        help="Required building/weather IDs; missing IDs or a cap overflow fail.",
    )
    collect_parser.add_argument("--steps", type=int, default=8640)
    collect_parser.add_argument("--seed", type=int, default=17)
    collect_parser.add_argument(
        "--quota-cycle",
        choices=sorted(VALID_QUOTA_CYCLES),
        default="cycle_1_d1_d5",
    )
    collect_parser.add_argument("--workers", type=int, default=4)
    collect_parser.add_argument("--fallback-workers", type=int, default=2)
    collect_parser.add_argument("--output-dir", type=Path, default=None)
    collect_parser.add_argument("--overwrite", action="store_true")

    train_parser = subparsers.add_parser(
        "train", help="Fine-tune a student checkpoint on BC + DAgger datasets."
    )
    train_parser.add_argument("--config", type=Path, default=None)
    train_parser.add_argument("--run-id", required=True)
    train_parser.add_argument("--round", type=int, required=True)
    train_parser.add_argument("--dataset-paths", nargs="+", required=True)
    train_parser.add_argument("--init-checkpoint", type=Path, default=None)
    train_parser.add_argument("--output-dir", type=Path, default=None)
    train_parser.add_argument("--owner", default=None)
    train_parser.add_argument("--seed", type=int, default=None)
    train_parser.add_argument("--epochs", type=int, default=None)
    train_parser.add_argument("--batch-size", type=int, default=None)
    train_parser.add_argument("--learning-rate", type=float, default=None)
    train_parser.add_argument("--num-workers", type=int, default=None)
    train_parser.add_argument("--no-amp", action="store_true")
    train_parser.add_argument("--device", default=None)
    train_parser.add_argument("--resume-from", type=Path, default=None)
    train_parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.command == "collect":
        if args.beta is None:
            args.beta = default_beta_for_round(args.round)
        run_collect(args)
        return 0
    if args.command == "train":
        run_train(args)
        return 0
    raise ValueError(f"Unsupported DAgger command: {args.command}")


if __name__ == "__main__":
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    raise SystemExit(main())
