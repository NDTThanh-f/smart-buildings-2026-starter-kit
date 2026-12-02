from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.training.collect_multiteacher_data import (
    _build_archive_payload,
    _collect_scenario,
    _collect_shard,
    _write_archive,
    build_output_stem,
    load_scenario_pairs,
)
from src.training.collect_multiteacher_data import (
    main as collect_main,
)
from src.utils.sharding import select_shard


def test_load_scenario_pairs_validates_and_preserves_index_order(tmp_path: Path):
    index_path = tmp_path / "synthetic_set.yaml"
    index_path.write_text(
        yaml.safe_dump(
            {
                "scenarios": [
                    {"building": "building_0500", "weather": "atlanta_1"},
                    {"building": "building_0501", "weather": "denver_1"},
                ]
            }
        ),
        encoding="utf-8",
    )

    assert load_scenario_pairs(index_path) == [
        ("building_0500", "atlanta_1"),
        ("building_0501", "denver_1"),
    ]


def test_rollout_stem_encodes_owner_session_and_global_shard():
    assert (
        build_output_stem("stage1_v1", "TV2", "s1", shard_index=4, total_shards=6)
        == "rollout_stage1_v1_TV2_s1_s4of6"
    )

    with pytest.raises(ValueError, match="shard_index"):
        build_output_stem("stage1_v1", "TV2", "s1", shard_index=6, total_shards=6)


def test_six_rollout_shards_cover_60_scenarios_with_ten_each():
    scenarios = [(f"building_{500 + index:04d}", "atlanta_1") for index in range(60)]
    shards = [
        select_shard(scenarios, shard_index=index, total_shards=6) for index in range(6)
    ]

    assert [len(shard) for shard in shards] == [10] * 6
    flattened = [scenario for shard in shards for scenario in shard]
    assert len(set(flattened)) == 60
    assert set(flattened) == set(scenarios)


def test_archive_is_loadable_without_pickle_and_wont_overwrite(tmp_path: Path):
    episode = {
        "scenario_id": "building_0500/atlanta_1",
        "building_id": "building_0500",
        "weather": "atlanta_1",
        "steps": 2,
        "total_reward": -1.0,
        "selected_teacher_counts": {"reactive": 2},
        "parser_metadata": {"zone_map": [[1, 0]], "n_continuous_action": 2},
        "observations": np.ones((2, 3), dtype=np.float32),
        "continuous_actions": np.zeros((2, 2), dtype=np.float32),
        "discrete_actions": np.zeros((2, 1), dtype=np.int32),
        "rewards": np.array([-0.5, -0.5], dtype=np.float32),
        "selected_teachers": np.array(["reactive", "reactive"], dtype="U16"),
    }
    payload = _build_archive_payload(
        [episode],
        run_id="stage1_v1",
        owner="TV2",
        session_id="s1",
        shard_index=4,
        total_shards=6,
        steps_per_episode=2,
    )
    archive_path = tmp_path / "rollout.npz"
    _write_archive(archive_path, payload, overwrite=False)

    with np.load(archive_path, allow_pickle=False) as archive:
        assert archive["schema_version"].item() == 1
        assert archive["episode_000_observations"].shape == (2, 3)
        episodes = json.loads(archive["episodes_json"].item())
        assert episodes[0]["parser_metadata"]["zone_map"] == [[1, 0]]

    with pytest.raises(FileExistsError, match="already exists"):
        _write_archive(archive_path, payload, overwrite=False)


def test_collect_scenario_emits_teacher_actions_and_parser_metadata():
    repo_root = Path(__file__).resolve().parents[2]
    scenario_dir = (
        repo_root
        / "smart_buildings"
        / "training_scenarios"
        / "building_train_1"
        / "fairbanks_1"
    )
    episode = _collect_scenario(
        {
            "scenarios_dir": str(scenario_dir.parents[1]),
            "building_id": "building_train_1",
            "weather": "fairbanks_1",
            "steps": 1,
        }
    )

    assert episode["steps"] == 1
    assert episode["observations"].shape[0] == 1
    assert episode["continuous_actions"].dtype == np.float32
    assert episode["discrete_actions"].dtype == np.int32
    assert episode["selected_teachers"].shape == (1,)
    assert "observation_field_names" in episode["parser_metadata"]


def test_collect_shard_runs_scenarios_in_parallel():
    repo_root = Path(__file__).resolve().parents[2]
    scenarios_dir = repo_root / "smart_buildings" / "training_scenarios"
    episodes = _collect_shard(
        scenarios_dir=scenarios_dir,
        shard_pairs=[
            ("building_train_1", "fairbanks_1"),
            ("building_train_2", "phoenix_6"),
        ],
        steps=1,
        workers=2,
        fallback_workers=1,
    )

    assert [episode["scenario_id"] for episode in episodes] == [
        "building_train_1/fairbanks_1",
        "building_train_2/phoenix_6",
    ]
    assert all(episode["steps"] == 1 for episode in episodes)


def test_collector_writes_session_specific_archive_and_manifest(
    tmp_path: Path, monkeypatch
):
    scenario_index = tmp_path / "synthetic_set.yaml"
    scenario_index.write_text(
        yaml.safe_dump(
            {
                "scenarios": [
                    {
                        "building": f"building_{500 + i:04d}",
                        "weather": f"atlanta_{i + 1}",
                    }
                    for i in range(6)
                ]
            }
        ),
        encoding="utf-8",
    )
    episode = {
        "scenario_id": "building_0504/atlanta_5",
        "building_id": "building_0504",
        "weather": "atlanta_5",
        "steps": 1,
        "total_reward": -1.0,
        "selected_teacher_counts": {"reactive": 1},
        "parser_metadata": {"n_continuous_action": 1},
        "observations": np.ones((1, 2), dtype=np.float32),
        "continuous_actions": np.zeros((1, 1), dtype=np.float32),
        "discrete_actions": np.zeros((1, 1), dtype=np.int32),
        "rewards": np.array([-1.0], dtype=np.float32),
        "selected_teachers": np.array(["reactive"], dtype="U16"),
    }

    def fake_collect_shard(**kwargs):
        assert kwargs["shard_pairs"] == [("building_0504", "atlanta_5")]
        return [episode]

    monkeypatch.setattr(
        "src.training.collect_multiteacher_data._collect_shard", fake_collect_shard
    )
    output_dir = tmp_path / "output_data"
    args = [
        "--run-id",
        "stage1_test",
        "--owner",
        "TV2",
        "--session-id",
        "s1",
        "--shard-index",
        "4",
        "--total-shards",
        "6",
        "--workers",
        "1",
        "--fallback-workers",
        "1",
        "--steps",
        "1",
        "--expected-buildings",
        "6",
        "--expected-scenarios",
        "6",
        "--scenario-index",
        str(scenario_index),
        "--scenarios-dir",
        str(tmp_path / "scenarios"),
        "--output-dir",
        str(output_dir),
    ]

    assert collect_main(args) == 0
    stem = "rollout_stage1_test_TV2_s1_s4of6"
    archive_path = output_dir / f"{stem}.npz"
    manifest_path = output_dir / f"{stem}.json"
    assert archive_path.is_file()
    assert manifest_path.is_file()
    with np.load(archive_path, allow_pickle=False) as archive:
        assert archive["shard_index"].item() == 4
        assert archive["owner"].item() == "TV2"

    with pytest.raises(FileExistsError, match="already exists"):
        collect_main(args)
