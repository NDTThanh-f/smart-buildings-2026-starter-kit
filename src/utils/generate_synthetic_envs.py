#!/usr/bin/env python3
"""Generate and audit synthetic training buildings and scenarios (TV2 / D1-4).

Generates ``count`` (default: 60) synthetic training buildings from seeds >= 500
with compact footprints ``width=(320, 420)``, ``height=(180, 260)`` per PLAN.md,
skips any sliver-zone seeds (< 20 m^2), pairs buildings with recorded weather
strips (default: 1 strip per building -> 60 scenarios = 518,400 steps), and
enforces zero overlap with ``VAL_BUILDING_IDS``. Run this generator once, then
share the resulting index and scenario tree with rollout sessions; output paths
are seed-based and are not intended for concurrent generation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.manifest import (
    VAL_BUILDING_IDS,
    RunTimer,
    save_manifest,
    validate_split_and_leakage,
)

DEFAULT_SYNTH_BUILDINGS_DIR = Path("data/synthetic_buildings")
DEFAULT_SYNTH_SCENARIOS_DIR = Path("data/synthetic_scenarios")
DEFAULT_WEATHER_DIR = Path("smart_buildings/weather")

SYNTHETIC_RANGES: dict[str, Any] = {
    "width": (320, 420),
    "height": (180, 260),
    "num_floors": (2, 4),
    "min_room_size": (30, 60),
    "room_size_span": (11, 16),
    "shape_ratio": (0.28, 0.40),
    "composite_coverage": (0.65, 0.85),
    "composite_style": "architectural",
    "num_ahus": (3, 7),
    "occupants_per_zone": (1, 2),
}


def build_synthetic_config(
    seed: int,
    name: str,
    building_shape: str = "composite",
    materials: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Generate a single synthetic building config with compact footprint ranges."""
    from smart_buildings.smart_control.utils.config_generator import generate_config

    config = generate_config(
        name=name,
        seed=seed,
        building_shape=building_shape,
        **SYNTHETIC_RANGES,
    )
    if materials is not None:
        config["materials"] = materials
    return config


def _stratified_materials(seeds: list[int], use_materials: bool) -> list[dict[str, float] | None]:
    if not use_materials:
        return [None] * len(seeds)
    from smart_buildings.smart_control.utils.materials import draw_materials

    digest = hashlib.sha256(repr(seeds).encode("utf-8")).digest()
    rng = random.Random(int.from_bytes(digest[:8], "big"))
    return draw_materials(rng, len(seeds))


def audit_training_buildings(building_ids: list[str]) -> int:
    """Assert zero overlap with VAL_BUILDING_IDS and return overlap count (0)."""
    b_set = set(building_ids)
    assert b_set.isdisjoint(VAL_BUILDING_IDS), (
        f"Data leakage detected! Overlap with validation buildings: "
        f"{sorted(b_set.intersection(VAL_BUILDING_IDS))}"
    )
    _, overlap_count = validate_split_and_leakage("train", building_ids)
    assert overlap_count == 0
    return overlap_count


def generate_synthetic_buildings(
    count: int = 60,
    start_seed: int = 500,
    shape: str = "composite",
    output_dir: Path = DEFAULT_SYNTH_BUILDINGS_DIR,
    use_materials: bool = True,
    max_seed_attempts: int = 1000,
    overwrite: bool = False,
) -> tuple[list[dict[str, Any]], list[int], list[Path]]:
    """Sample ``count`` valid buildings starting from ``start_seed`` (>= 500)."""
    if start_seed < 500:
        raise ValueError(f"start_seed must be >= 500 to avoid overlap, got {start_seed}")
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")

    from smart_buildings.smart_control.utils.scenario_generator import (
        check_zone_floor_areas,
        scenario_config_from_dict,
    )

    valid_configs: list[dict[str, Any]] = []
    valid_seeds: list[int] = []
    skipped_seeds: list[int] = []

    seed = start_seed
    attempts = 0
    while len(valid_configs) < count:
        if attempts >= max_seed_attempts:
            raise RuntimeError(
                f"Reached max_seed_attempts={max_seed_attempts} with only "
                f"{len(valid_configs)}/{count} valid buildings."
            )
        attempts += 1
        name = f"building_{seed:04d}"
        cfg = build_synthetic_config(seed=seed, name=name, building_shape=shape)
        try:
            check_zone_floor_areas(scenario_config_from_dict(cfg))
        except ValueError as err:
            print(f"  [skip] seed {seed}: {err}")
            skipped_seeds.append(seed)
            seed += 1
            continue

        valid_configs.append(cfg)
        valid_seeds.append(seed)
        seed += 1

    materials_list = _stratified_materials(valid_seeds, use_materials=use_materials)
    output_dir.mkdir(parents=True, exist_ok=True)
    written_paths: list[Path] = []
    for cfg, mats in zip(valid_configs, materials_list):
        if mats is not None:
            cfg["materials"] = mats
        yaml_path = output_dir / f"{cfg['name']}.yaml"
        if yaml_path.exists() and not overwrite:
            raise FileExistsError(
                f"Synthetic building already exists: {yaml_path}. "
                "Use --overwrite only to replace the generated building intentionally."
            )
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=yaml_path.parent,
                prefix=f".{yaml_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as f:
                temporary_path = Path(f.name)
                yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary_path, yaml_path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        written_paths.append(yaml_path)

    building_ids = [str(cfg["name"]) for cfg in valid_configs]
    audit_training_buildings(building_ids)
    return valid_configs, skipped_seeds, written_paths


def select_weather_pairings(
    building_names: list[str],
    weather_presets: list[str] | None = None,
    weathers_per_building: int = 1,
    seed: int = 500,
) -> list[tuple[str, str]]:
    """Pair each synthetic building with balanced recorded weather strips."""
    if weathers_per_building <= 0:
        raise ValueError("weathers_per_building must be >= 1")

    if weather_presets is None:
        from smart_buildings.smart_control.utils.scenario_generator import (
            list_recorded_weather_presets,
        )

        presets = sorted(list_recorded_weather_presets())
    else:
        presets = list(weather_presets)

    if not presets:
        raise RuntimeError("No recorded weather presets found.")

    # Interleave by station (strip index first, then station) so consecutive
    # buildings cover diverse climates evenly before repeating any strip.
    def _sort_key(preset: str) -> tuple[int, str]:
        parts = preset.rsplit("_", 1)
        if len(parts) == 2 and parts[1].isdigit():
            return (int(parts[1]), parts[0])
        return (0, preset)

    ordered = sorted(presets, key=_sort_key)
    rng = random.Random(seed)
    offset = rng.randrange(len(ordered))
    rotated = ordered[offset:] + ordered[:offset]

    pairs: list[tuple[str, str]] = []
    cursor = 0
    for b_name in building_names:
        seen_for_b: set[str] = set()
        picked = 0
        while picked < weathers_per_building:
            w_name = rotated[cursor % len(rotated)]
            cursor += 1
            if w_name in seen_for_b and len(rotated) >= weathers_per_building:
                continue
            seen_for_b.add(w_name)
            pairs.append((b_name, w_name))
            picked += 1
    return pairs


def generate_synthetic_scenarios(
    building_paths: list[Path],
    weather_presets: list[str] | None = None,
    weathers_per_building: int = 1,
    scenarios_dir: Path = DEFAULT_SYNTH_SCENARIOS_DIR,
    weather_dir: Path = DEFAULT_WEATHER_DIR,
    pairing_seed: int = 500,
) -> list[dict[str, Any]]:
    """Materialize config.gin, floor_plan.npy, zone_map.npy for each paired scenario."""
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config,
        load_scenario_from_parts,
    )

    path_by_name = {p.stem: p for p in building_paths}
    building_names = [p.stem for p in building_paths]
    audit_training_buildings(building_names)

    pairs = select_weather_pairings(
        building_names=building_names,
        weather_presets=weather_presets,
        weathers_per_building=weathers_per_building,
        seed=pairing_seed,
    )

    scenarios_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for b_name, w_name in pairs:
        b_path = path_by_name[b_name]
        w_path = weather_dir / f"{w_name}.yaml"
        if not w_path.exists():
            raise FileNotFoundError(f"Weather preset YAML not found: {w_path}")

        cfg = load_scenario_from_parts(
            str(b_path),
            str(w_path),
            output_base_dir=str(scenarios_dir),
        )
        res = generate_scenario_from_config(cfg)
        results.append(
            {
                "scenario_id": f"{b_name}/{w_name}",
                "building_id": b_name,
                "weather": w_name,
                "station": w_name.rsplit("_", 1)[0],
                "output_dir": str(res["output_dir"]),
                "num_rooms": int(res["num_rooms"]),
                "num_ahus": int(res["num_ahus"]),
            }
        )
        print(
            f"  [scenario] {b_name}/{w_name}: "
            f"rooms={res['num_rooms']}, ahus={res['num_ahus']}"
        )

    return results


def write_scenario_index(
    scenarios_dir: Path,
    scenario_records: list[dict[str, Any]],
    skipped_seeds: list[int],
    overwrite: bool = False,
) -> Path:
    """Save a reproducible index of generated training scenarios under data/."""
    index_path = scenarios_dir / "synthetic_set.yaml"
    payload = {
        "total_buildings": len({r["building_id"] for r in scenario_records}),
        "total_scenarios": len(scenario_records),
        "skipped_seeds": skipped_seeds,
        "scenarios": [
            {
                "building": r["building_id"],
                "weather": r["weather"],
                "num_rooms": r["num_rooms"],
                "num_ahus": r["num_ahus"],
            }
            for r in scenario_records
        ],
    }
    if index_path.exists() and not overwrite:
        raise FileExistsError(
            f"Synthetic scenario index already exists: {index_path}. "
            "Use --overwrite only to replace it intentionally."
        )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=index_path.parent,
            prefix=f".{index_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            temporary_path = Path(f.name)
            yaml.dump(payload, f, default_flow_style=False, sort_keys=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, index_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return index_path


def write_audit_artifact(
    run_id: str,
    scenario_records: list[dict[str, Any]],
    skipped_seeds: list[int],
    building_configs: list[dict[str, Any]],
    timer: RunTimer,
    start_seed: int,
    quota_cycle: str = "cycle_1_d1_d5",
    manifest_dir: Path = Path("artifacts/manifests"),
    audit_path: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Audit split/distribution and write both manifest and data_audit JSON."""
    building_ids = sorted({str(c["name"]) for c in building_configs})
    overlap_count = audit_training_buildings(building_ids)
    scenario_ids = [r["scenario_id"] for r in scenario_records]

    station_counts = dict(sorted(Counter(r["station"] for r in scenario_records).items()))
    weather_counts = dict(sorted(Counter(r["weather"] for r in scenario_records).items()))
    room_counts = [r["num_rooms"] for r in scenario_records]
    ahu_counts = [r["num_ahus"] for r in scenario_records]

    audit_payload = {
        "run_id": run_id,
        "split": "train",
        "audit_overlap_count": overlap_count,
        "val_building_ids_checked": sorted(VAL_BUILDING_IDS),
        "num_buildings": len(building_ids),
        "num_scenarios": len(scenario_ids),
        "skipped_seeds": skipped_seeds,
        "footprint_ranges": {
            "width": list(SYNTHETIC_RANGES["width"]),
            "height": list(SYNTHETIC_RANGES["height"]),
        },
        "station_distribution": station_counts,
        "weather_strip_distribution": weather_counts,
        "rooms_summary": {
            "min": min(room_counts) if room_counts else 0,
            "max": max(room_counts) if room_counts else 0,
            "mean": round(sum(room_counts) / len(room_counts), 2) if room_counts else 0.0,
        },
        "ahus_summary": {
            "min": min(ahu_counts) if ahu_counts else 0,
            "max": max(ahu_counts) if ahu_counts else 0,
            "mean": round(sum(ahu_counts) / len(ahu_counts), 2) if ahu_counts else 0.0,
        },
        "building_ids": building_ids,
        "scenario_ids": scenario_ids,
    }

    manifest_dir.mkdir(parents=True, exist_ok=True)
    if audit_path is None:
        audit_path = manifest_dir / f"data_audit_{run_id}.json"
    if audit_path.exists() and not overwrite:
        raise FileExistsError(
            f"Data audit already exists: {audit_path}. "
            "Use --overwrite only to replace it intentionally."
        )
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=audit_path.parent,
            prefix=f".{audit_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            temporary_path = Path(f.name)
            json.dump(audit_payload, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, audit_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    manifest_cfg = {
        "owner": "TV2",
        "task": "generate_synthetic_train_envs",
        "seed": start_seed,
        "split": "train",
        "quota_cycle": quota_cycle,
        "device": "cpu",
        "teacher_version": "none",
        "model_version": "none",
        "count": len(building_ids),
        "weathers_per_building": (
            len(scenario_ids) // len(building_ids) if building_ids else 0
        ),
        "footprint_ranges": SYNTHETIC_RANGES,
    }
    manifest_stats = {
        "split": "train",
        "building_ids": building_ids,
        "scenario_ids": scenario_ids,
        "total_episodes": len(scenario_ids),
        "total_steps": len(scenario_ids) * 8640,
        "wall_time_minutes": timer.elapsed_minutes(),
        "metrics": {
            "num_buildings": len(building_ids),
            "num_scenarios": len(scenario_ids),
            "skipped_seeds_count": len(skipped_seeds),
            "audit_overlap_count": overlap_count,
        },
    }
    manifest_path = save_manifest(
        run_id=run_id,
        config=manifest_cfg,
        stats=manifest_stats,
        out_dir=manifest_dir,
        overwrite=overwrite,
    )
    return manifest_path, audit_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate 60+ synthetic training buildings and scenarios (seed >= 500)."
    )
    parser.add_argument("--run-id", default="synth_60b_v1", help="Unique run_id for manifest/audit.")
    parser.add_argument("--start-seed", type=int, default=500, help="Starting seed (>= 500).")
    parser.add_argument("--count", type=int, default=60, help="Number of valid buildings to generate.")
    parser.add_argument("--shape", default="composite", help="Building footprint shape.")
    parser.add_argument(
        "--weathers-per-building",
        type=int,
        default=1,
        help="Recorded weather strips paired per building (default: 1 -> 60 scenarios).",
    )
    parser.add_argument(
        "--weathers",
        nargs="*",
        default=None,
        help="Optional explicit subset of weather preset names.",
    )
    parser.add_argument(
        "--buildings-dir",
        type=Path,
        default=DEFAULT_SYNTH_BUILDINGS_DIR,
        help="Output directory for synthetic building YAMLs (gitignored under data/).",
    )
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=DEFAULT_SYNTH_SCENARIOS_DIR,
        help="Output directory for materialized synthetic scenarios.",
    )
    parser.add_argument("--no-materials", action="store_true", help="Disable stratified materials.")
    parser.add_argument("--buildings-only", action="store_true", help="Skip scenario generation.")
    parser.add_argument("--quota-cycle", default="cycle_1_d1_d5", help="Quota cycle tag for manifest.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing manifest for run_id.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    timer = RunTimer()

    print(
        f"[SyntheticEnv] Generating {args.count} buildings from seed >= {args.start_seed} "
        f"(footprint {SYNTHETIC_RANGES['width']} x {SYNTHETIC_RANGES['height']})..."
    )
    configs, skipped_seeds, building_paths = generate_synthetic_buildings(
        count=args.count,
        start_seed=args.start_seed,
        shape=args.shape,
        output_dir=args.buildings_dir,
        use_materials=not args.no_materials,
        overwrite=args.overwrite,
    )
    print(
        f"[SyntheticEnv] Generated {len(configs)} valid buildings "
        f"(skipped {len(skipped_seeds)} sliver seeds)."
    )

    scenario_records: list[dict[str, Any]] = []
    if not args.buildings_only:
        scenario_records = generate_synthetic_scenarios(
            building_paths=building_paths,
            weather_presets=args.weathers,
            weathers_per_building=args.weathers_per_building,
            scenarios_dir=args.scenarios_dir,
            pairing_seed=args.start_seed,
        )
        index_path = write_scenario_index(
            args.scenarios_dir,
            scenario_records,
            skipped_seeds,
            overwrite=args.overwrite,
        )
        print(f"[SyntheticEnv] Wrote scenario index: {index_path}")

    manifest_path, audit_path = write_audit_artifact(
        run_id=args.run_id,
        scenario_records=scenario_records,
        skipped_seeds=skipped_seeds,
        building_configs=configs,
        timer=timer,
        start_seed=args.start_seed,
        quota_cycle=args.quota_cycle,
        overwrite=args.overwrite,
    )
    print(f"[SyntheticEnv] Saved manifest: {manifest_path}")
    print(f"[SyntheticEnv] Saved audit: {audit_path}")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("WRAPT_DISABLE_EXTENSIONS", "true")
    raise SystemExit(main())
