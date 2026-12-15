import csv
import json
import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.features.graph_parser import (
    AHU_FEATURE_NAMES,
    PLANT_FEATURE_NAMES,
    ZONE_FEATURE_NAMES,
)
from src.models.policy_net import StudentPolicyNet
from src.training.collect_multiteacher_data import _build_archive_payload
from src.training.train_distill import (
    EpisodeFeatures,
    _BatchCollator,
    _checkpoint_payload,
    _encode_episode,
    _load_checkpoint,
    _model_inputs,
    _pre_normalize_episodes,
    _split_episodes,
    _student_model_config,
    _upgrade_history_fields,
    _validate_checkpoint_normalization,
    collate_batch,
    compute_loss,
    compute_normalization,
    load_rollout_archives,
    train,
)


def _metadata():
    return {
        "n_continuous_action": 8,
        "n_discrete_action": 2,
        "observation_field_names": [
            "vav_1_zone_air_temperature_sensor",
            "vav_1_zone_air_heating_temperature_setpoint_sensor",
            "vav_1_zone_air_cooling_temperature_setpoint_sensor",
            "vav_1_supply_air_flowrate_setpoint",
            "vav_1_supply_air_damper_percentage_command",
            "vav_1_reheat_valve_percentage_command",
            "ahu_1_supply_air_temperature_sensor",
            "ahu_1_supply_air_temperature_setpoint",
            "ahu_1_supply_air_static_pressure_sensor",
            "ahu_1_supply_air_static_pressure_setpoint",
            "ahu_1_supply_air_flowrate_sensor",
            "ahu_1_supply_air_flowrate_setpoint",
            "ahu_1_outside_air_temperature_sensor",
            "ahu_1_cooling_request_count",
            "ahu_1_recirculation_percentage_command",
            "ahu_1_supply_fan_run_command",
            "hws_supply_water_temperature_sensor",
            "comfort_mode_now",
            "comfort_mode_soon",
            "num_occupants",
            "hod_cos_000",
            "hod_sin_000",
            "dow_cos_000",
            "dow_sin_000",
        ],
        "temp_indices": [0],
        "pressure_indices": [1, 2],
        "recirculation_indices": [3],
        "water_indices": [4, 5],
        "zone_action_indices": {
            "VAV_1": {
                "supply_air_damper_percentage_command": 6,
                "reheat_valve_percentage_command": 7,
            }
        },
        "ahu_zone_assignments": {"AHU_1": ["room_1"]},
    }


def _episode(scenario_id: str, building_id: str):
    observations = np.asarray(
        [
            [
                295.0,
                290.0,
                300.0,
                1.0,
                0.5,
                0.2,
                291.0,
                285.0,
                300.0,
                400.0,
                100.0,
                120.0,
                280.0,
                1.0,
                0.5,
                1.0,
                320.0,
                1.0,
                0.0,
                3.0,
                0.0,
                1.0,
                0.0,
                1.0,
            ],
            [
                296.0,
                290.0,
                300.0,
                1.0,
                0.5,
                0.2,
                292.0,
                285.0,
                300.0,
                400.0,
                100.0,
                120.0,
                281.0,
                1.0,
                0.5,
                1.0,
                320.0,
                1.0,
                0.0,
                3.0,
                0.0,
                1.0,
                0.0,
                1.0,
            ],
        ],
        dtype=np.float32,
    )
    return {
        "scenario_id": scenario_id,
        "building_id": building_id,
        "parser_metadata": _metadata(),
        "observations": observations,
        "continuous_actions": np.zeros((2, 8), dtype=np.float32),
        "discrete_actions": np.zeros((2, 2), dtype=np.int32),
    }


def _feature_episode(scenario_id: str, ahu_count: int = 1) -> EpisodeFeatures:
    return EpisodeFeatures(
        scenario_id=scenario_id,
        building_id=scenario_id.split("/", 1)[0],
        x_zone=np.zeros((1, 1, len(ZONE_FEATURE_NAMES)), dtype=np.float32),
        x_ahu=np.zeros((1, ahu_count, len(AHU_FEATURE_NAMES)), dtype=np.float32),
        x_plant=np.zeros((1, 1, len(PLANT_FEATURE_NAMES)), dtype=np.float32),
        zone_actions=np.zeros((1, 1, 2), dtype=np.float32),
        ahu_actions=np.zeros((1, ahu_count, 3), dtype=np.float32),
        plant_actions=np.zeros((1, 3), dtype=np.float32),
        plant_action_mask=np.ones((1, 3), dtype=np.bool_),
        discrete_actions=np.zeros((1, ahu_count + 1), dtype=np.float32),
        discrete_action_mask=np.ones((1, ahu_count + 1), dtype=np.bool_),
    )


def test_episode_reserves_missing_pump_and_rejects_extra_discrete_commands():
    episode = _episode("a/weather", "a")
    metadata = episode.pop("parser_metadata")
    metadata["n_discrete_action"] = 1
    episode["discrete_actions"] = np.ones((2, 1), dtype=np.int32)
    encoded = _encode_episode(metadata=metadata, **episode)
    np.testing.assert_array_equal(encoded.discrete_actions, [[1, 0], [1, 0]])
    np.testing.assert_array_equal(
        encoded.discrete_action_mask, [[True, False], [True, False]]
    )

    metadata["n_discrete_action"] = 3
    episode["discrete_actions"] = np.zeros((2, 3), dtype=np.int32)
    with pytest.raises(ValueError, match="at most one pump"):
        _encode_episode(metadata=metadata, **episode)


def test_episode_rejects_extra_plant_pressure_instead_of_dropping_a_command():
    episode = _episode("a/weather", "a")
    metadata = episode.pop("parser_metadata")
    metadata["pressure_indices"].append(8)
    metadata["n_continuous_action"] = 9
    episode["continuous_actions"] = np.zeros((2, 9), dtype=np.float32)
    with pytest.raises(ValueError, match="at most one plant pressure"):
        _encode_episode(metadata=metadata, **episode)


def test_mixed_ahu_batch_aligns_pump_and_excludes_padding_from_both_losses():
    small = _feature_episode("small/weather", ahu_count=5)
    large = _feature_episode("large/weather", ahu_count=7)
    small.discrete_actions[0] = [1, 0, 1, 0, 1, 1]
    large.discrete_action_mask[0, -1] = False
    episodes = [small, large]
    stats = compute_normalization(episodes)
    batch = collate_batch([(small, 0), (large, 0)], window_size=2, norm_stats=stats)
    normalized = _pre_normalize_episodes(episodes, stats)
    optimized = _BatchCollator(2)([(ep, 0) for ep in normalized])
    for name in batch:
        torch.testing.assert_close(batch[name], optimized[name])

    assert batch["ahu_mask"].tolist() == [[True] * 5 + [False] * 2, [True] * 7]
    assert batch["target_discrete"][0].tolist() == [1, 0, 1, 0, 1, 0, 0, 1]
    assert batch["target_discrete_mask"].tolist() == [
        [True] * 5 + [False, False, True],
        [True] * 7 + [False],
    ]

    # Missing a fan label must not suppress that AHU's continuous targets.
    batch["target_discrete_mask"][0, 0] = False
    continuous = torch.full((2, 2 + 7 * 3 + 3), 0.5, requires_grad=True)
    logits = torch.zeros(2, 8, requires_grad=True)
    loss, _ = compute_loss((continuous, logits), batch, physics_weight=0.0)
    loss.backward()
    ahu_grad = continuous.grad[:, 2:-3].reshape(2, 7, 3)
    expected_grad_mask = batch["ahu_mask"].unsqueeze(-1).expand_as(ahu_grad)
    assert torch.equal(ahu_grad.ne(0), expected_grad_mask)
    assert torch.equal(logits.grad.ne(0), batch["target_discrete_mask"])
    assert logits.grad[0, -1] < 0


@pytest.mark.parametrize(
    "arch_type",
    [
        "attention", "attention_pe", "attention_pe_ctx",
        "gru", "gru_ctx", "mlp", "mlp_ctx",
    ],
)
def test_real_zero_ahus_match_unpadded_inference_in_mixed_batch(arch_type):
    small = _feature_episode("small/weather", ahu_count=5)
    large = _feature_episode("large/weather", ahu_count=7)
    stats = compute_normalization([small, large])
    batch = collate_batch([(small, 0), (large, 0)], window_size=2, norm_stats=stats)
    single = collate_batch([(small, 0)], window_size=2, norm_stats=stats)
    # All real AHUs normalize to zero. Only padded slots have nonzero features.
    batch["x_ahu"][0, :, 5:] = 123.0
    model = StudentPolicyNet(
        arch_type=arch_type, hidden_dim=16, num_layers=1, num_heads=2, dropout=0.0
    ).eval()
    with torch.no_grad():
        cont, logits = model(*_model_inputs(batch))
        expected_cont, expected_logits = model(
            single["x_zone"], single["x_ahu"], single["x_plant"], single["mask"]
        )
    torch.testing.assert_close(cont[0, : 2 + 5 * 3], expected_cont[0, :-3])
    torch.testing.assert_close(cont[0, -3:], expected_cont[0, -3:])
    torch.testing.assert_close(logits[0, :5], expected_logits[0, :-1])
    torch.testing.assert_close(logits[0, -1], expected_logits[0, -1])


def test_dagger_archive_separates_executed_action_history_from_labels(tmp_path):
    episode = _episode("building_0500/fairbanks_1", "building_0500")
    episode.update(
        weather="fairbanks_1",
        steps=2,
        total_reward=0.0,
        selected_teacher_counts={"reactive": 2},
        rewards=np.zeros(2),
        selected_teachers=np.array(["reactive", "reactive"]),
        executed_continuous_actions=np.full((2, 8), 0.5, dtype=np.float32),
        executed_discrete_actions=np.ones((2, 2), dtype=np.int32),
    )
    archive = tmp_path / "dagger_r1.npz"
    payload = _build_archive_payload(
        [episode],
        "tv1_dagger_attention_r1",
        "tv1",
        "k0",
        0,
        1,
        2,
        schema_version=2,
    )
    np.savez(archive, **payload)
    (encoded,) = load_rollout_archives(archive)
    np.testing.assert_array_equal(encoded.x_zone[1, 0, -2:], [0.5, 0.5])
    np.testing.assert_array_equal(encoded.x_ahu[1, 0, -3:], [0.5, 0.5, 0.5])
    np.testing.assert_array_equal(encoded.x_plant[1, 0, -3:-1], [0.5, 0.5])
    assert not encoded.zone_actions.any()
    assert not encoded.discrete_actions.any()

    del payload["episode_000_executed_continuous_actions"]
    np.savez(archive, **payload)
    with pytest.raises(ValueError, match="missing arrays.*executed_continuous_actions"):
        load_rollout_archives(archive)

    payload["schema_version"] = np.asarray(1)
    np.savez(archive, **payload)
    with pytest.raises(ValueError, match="Legacy DAgger archive"):
        load_rollout_archives(archive)


def _write_archive(path, episodes, total_shards=1, merged=False):
    payload = {
        "schema_version": np.asarray(1, dtype=np.int32),
        "run_id": np.asarray("tv2_test_rollout"),
        "owner": np.asarray("TV2"),
        "shard_index": np.asarray(-1 if merged else 0, dtype=np.int32),
        "total_shards": np.asarray(total_shards, dtype=np.int32),
        "episodes_json": np.asarray(
            json.dumps(
                [
                    {
                        "scenario_id": episode["scenario_id"],
                        "building_id": episode["building_id"],
                        "steps": len(episode["observations"]),
                        "parser_metadata": episode["parser_metadata"],
                    }
                    for episode in episodes
                ]
            )
        ),
    }
    if not merged:
        payload["session_id"] = np.asarray("test-session")
    for index, episode in enumerate(episodes):
        prefix = f"episode_{index:03d}_"
        for key in ("observations", "continuous_actions", "discrete_actions"):
            payload[prefix + key] = episode[key]
    np.savez_compressed(path, **payload)


def test_rollout_archive_to_masked_distillation_batch(tmp_path):
    archive_path = tmp_path / "rollouts.npz"
    _write_archive(
        archive_path,
        [
            _episode("building_0500/atlanta_1", "building_0500"),
            _episode("building_0501/denver_1", "building_0501"),
        ],
    )
    episodes = load_rollout_archives(archive_path)
    stats = compute_normalization(episodes)
    batch = collate_batch(
        [(episodes[0], 0), (episodes[1], 1)],
        window_size=4,
        norm_stats=stats,
    )
    normalized_episodes = _pre_normalize_episodes(episodes, stats)
    optimized_batch = _BatchCollator(4)(
        [(normalized_episodes[0], 0), (normalized_episodes[1], 1)]
    )
    model = StudentPolicyNet(
        arch_type="gru", hidden_dim=32, num_layers=1, num_heads=4, dropout=0.0
    )

    outputs = model(*_model_inputs(batch))
    loss, parts = compute_loss(outputs, batch, physics_weight=0.1)
    loss.backward()

    assert batch["x_zone"].shape == (2, 4, 1, len(ZONE_FEATURE_NAMES))
    assert batch["x_ahu"].shape == (2, 4, 1, len(AHU_FEATURE_NAMES))
    assert batch["x_plant"].shape == (2, 4, 1, len(PLANT_FEATURE_NAMES))
    for name in batch:
        assert torch.allclose(batch[name], optimized_batch[name])
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())


def test_split_episodes_keeps_matching_scenarios_together():
    episodes = [
        _feature_episode("building_0500/fairbanks_1"),
        _feature_episode("building_0501/atlanta_1"),
        _feature_episode("building_0500/fairbanks_1"),
        _feature_episode("building_0502/denver_1"),
    ]

    train_episodes, validation_episodes = _split_episodes(
        episodes, seed=17, validation_fraction=0.5
    )

    train_scenarios = {episode.scenario_id for episode in train_episodes}
    validation_scenarios = {episode.scenario_id for episode in validation_episodes}
    assert train_scenarios.isdisjoint(validation_scenarios)
    assert sum(
        episode.scenario_id == "building_0500/fairbanks_1" for episode in train_episodes
    ) in (0, 2)


def test_checkpoint_normalization_requires_compatible_spec_and_stats():
    feature_spec = {
        "history_size": 4,
        "zone_features": list(ZONE_FEATURE_NAMES),
        "ahu_features": list(AHU_FEATURE_NAMES),
        "plant_features": list(PLANT_FEATURE_NAMES),
        "continuous_layout": "zone_2_then_ahu_3_then_plant_3",
        "discrete_layout": "ahu_then_pump",
        "temperature_target_center_k": 293.0,
        "temperature_target_scale_k": 10.0,
    }
    stats = {
        group: {
            "mean": np.zeros(size, dtype=np.float32).tolist(),
            "std": np.ones(size, dtype=np.float32).tolist(),
        }
        for group, size in (
            ("zone", len(ZONE_FEATURE_NAMES)),
            ("ahu", len(AHU_FEATURE_NAMES)),
            ("plant", len(PLANT_FEATURE_NAMES)),
        )
    }
    checkpoint = {"feature_spec": feature_spec, "norm_stats": stats}

    assert _validate_checkpoint_normalization(checkpoint, 4) == stats

    bad_spec = dict(feature_spec, continuous_layout="unsupported")
    with pytest.raises(ValueError, match="continuous_layout"):
        _validate_checkpoint_normalization(
            {"feature_spec": bad_spec, "norm_stats": stats}, 4
        )

    bad_stats = {
        **stats,
        "zone": {**stats["zone"], "std": [0.0] * len(ZONE_FEATURE_NAMES)},
    }
    with pytest.raises(ValueError, match="non-finite values or a non-positive std"):
        _validate_checkpoint_normalization(
            {"feature_spec": feature_spec, "norm_stats": bad_stats}, 4
        )


def test_batch_collator_is_picklable():
    collator = _BatchCollator(window_size=16)

    assert pickle.loads(pickle.dumps(collator)).window_size == 16


def test_merged_rollout_archive_without_session_id_is_loaded(tmp_path):
    archive_path = tmp_path / "rollouts_merged.npz"
    _write_archive(
        archive_path,
        [
            _episode("building_0500/atlanta_1", "building_0500"),
            _episode("building_0501/denver_1", "building_0501"),
        ],
        total_shards=5,
        merged=True,
    )

    episodes = load_rollout_archives(archive_path)

    assert [episode.scenario_id for episode in episodes] == [
        "building_0500/atlanta_1",
        "building_0501/denver_1",
    ]


def test_merged_rollout_archive_cannot_be_mixed_with_raw_shards(tmp_path):
    archive_dir = tmp_path / "rollouts"
    archive_dir.mkdir()
    episodes = [
        _episode("building_0500/atlanta_1", "building_0500"),
        _episode("building_0501/denver_1", "building_0501"),
    ]
    _write_archive(
        archive_dir / "rollouts_merged.npz",
        episodes,
        total_shards=5,
        merged=True,
    )
    _write_archive(archive_dir / "rollouts_shard.npz", episodes, total_shards=5)

    with pytest.raises(ValueError, match="must be loaded alone"):
        load_rollout_archives(archive_dir)


def test_incomplete_rollout_shard_set_is_rejected(tmp_path):
    archive_path = tmp_path / "partial.npz"
    _write_archive(
        archive_path,
        [_episode("building_0500/atlanta_1", "building_0500")],
        total_shards=2,
    )

    with pytest.raises(ValueError, match="Incomplete rollout shard set"):
        load_rollout_archives(archive_path)


def test_student_checkpoint_maps_predictions_to_transfer_action(tmp_path, monkeypatch):
    from smart_buildings.baselines.transfer_policy import TransferPolicy

    model = StudentPolicyNet(
        arch_type="mlp", hidden_dim=32, num_layers=1, num_heads=4, dropout=0.0
    )
    checkpoint_path = tmp_path / "best.pt"
    torch.save(
        {
            "run_id": "tv1_test",
            "model_config": {
                "arch_type": "mlp",
                "hidden_dim": 32,
                "num_layers": 1,
                "num_heads": 4,
                "dropout": 0.0,
            },
            "feature_spec": {
                "history_size": 4,
                "continuous_layout": "zone_2_then_ahu_3_then_plant_3",
                "discrete_layout": "ahu_then_pump",
            },
            "norm_stats": {
                "zone": {"mean": [0.0] * 10, "std": [1.0] * 10},
                "ahu": {"mean": [0.0] * 13, "std": [1.0] * 13},
                "plant": {"mean": [0.0] * 11, "std": [1.0] * 11},
            },
            "model_state_dict": model.state_dict(),
        },
        checkpoint_path,
    )
    monkeypatch.setenv("SMART_BUILDINGS_STUDENT_CHECKPOINT", str(checkpoint_path))
    policy = TransferPolicy(_metadata(), action_spec=None)
    observation = _episode("building_0500/atlanta_1", "building_0500")["observations"][
        0
    ]

    action = policy.get_action(observation)

    assert action["continuous_action"].shape == (8,)
    assert action["continuous_action"].dtype == np.float32
    assert np.isfinite(action["continuous_action"]).all()
    assert np.all(np.abs(action["continuous_action"]) <= 1.0)
    assert action["discrete_action"].shape == (2,)
    assert action["discrete_action"].dtype == np.int32
    assert set(action["discrete_action"]) <= {0, 1}


def test_distillation_writes_best_last_history_and_manifest(tmp_path):
    archive_path = tmp_path / "rollouts.npz"
    _write_archive(
        archive_path,
        [
            _episode("building_0500/atlanta_1", "building_0500"),
            _episode("building_0501/denver_1", "building_0501"),
        ],
    )
    run_id = "tv1_test_distill"
    output_dir = tmp_path / "checkpoints" / run_id
    config = {
        "owner": "tv1",
        "seed": 7,
        "quota_cycle": "cycle_1_d1_d5",
        "manifest_dir": str(tmp_path / "artifacts" / "manifests"),
        "data": {"history_size": 4},
        "model": {
            "arch_type": "mlp",
            "hidden_dim": 16,
            "num_layers": 1,
            "num_heads": 4,
            "dropout": 0.0,
        },
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "validation_fraction": 0.5,
            "overfit_gate": {
                "batch_size": 4,
                "steps": 100,
                "minimum_improvement": 0.2,
            },
        },
    }
    initial_model = StudentPolicyNet(**config["model"])
    initial_norm_stats = {
        group: {
            "mean": np.zeros(size, dtype=np.float32).tolist(),
            "std": np.ones(size, dtype=np.float32).tolist(),
        }
        for group, size in (
            ("zone", len(ZONE_FEATURE_NAMES)),
            ("ahu", len(AHU_FEATURE_NAMES)),
            ("plant", len(PLANT_FEATURE_NAMES)),
        )
    }
    init_checkpoint_path = tmp_path / "initial.pt"
    torch.save(
        {
            "model_config": _student_model_config(initial_model),
            "model_state_dict": initial_model.state_dict(),
            "feature_spec": {
                "history_size": 4,
                "zone_features": list(ZONE_FEATURE_NAMES),
                "ahu_features": list(AHU_FEATURE_NAMES),
                "plant_features": list(PLANT_FEATURE_NAMES),
                "continuous_layout": "zone_2_then_ahu_3_then_plant_3",
                "discrete_layout": "ahu_then_pump",
                "temperature_target_center_k": 293.0,
                "temperature_target_scale_k": 10.0,
            },
            "norm_stats": initial_norm_stats,
        },
        init_checkpoint_path,
    )

    best_path = train(
        config=config,
        run_id=run_id,
        dataset_path=[archive_path],
        output_dir=output_dir,
        device_name="cpu",
        init_checkpoint_path=init_checkpoint_path,
    )

    assert best_path.is_file()
    assert (output_dir / "last.pt").is_file()
    assert (output_dir / "history.csv").is_file()
    checkpoint = _load_checkpoint(best_path, torch.device("cpu"))
    assert checkpoint["run_id"] == run_id
    assert checkpoint["config"]["training"]["num_workers"] == 0
    assert checkpoint["norm_stats"] == initial_norm_stats
    assert (tmp_path / "artifacts" / "manifests" / f"{run_id}.json").is_file()
    with (tmp_path / "artifacts" / "manifests" / f"{run_id}.json").open(
        "r", encoding="utf-8"
    ) as manifest_file:
        manifest = json.load(manifest_file)
    assert manifest["config"]["init_checkpoint"] == str(init_checkpoint_path)


@pytest.mark.parametrize("arch_type", ["attention_pe", "attention_pe_ctx"])
def test_attention_pe_model_config_preserves_history_size(arch_type: str):
    from src.models.policy_net import build_model

    model = build_model(
        {
            "data": {"history_size": 4},
            "model": {
                "arch_type": arch_type,
                "hidden_dim": 16,
                "num_layers": 1,
                "num_heads": 4,
                "dropout": 0.0,
            },
        }
    )
    model_config = _student_model_config(model)
    restored = StudentPolicyNet(**model_config)

    assert model_config["max_history"] == 4
    restored.load_state_dict(model.state_dict(), strict=True)


def test_amp_scaler_state_is_saved_in_training_checkpoint():
    model = StudentPolicyNet(
        arch_type="mlp", hidden_dim=8, num_layers=1, num_heads=2, dropout=0.0
    )
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)

    payload = _checkpoint_payload(
        run_id="tv1_amp_checkpoint",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=1,
        global_step=1,
        best_validation_loss=1.0,
        model_config=_student_model_config(model),
        norm_stats={},
        config={"data": {"history_size": 4}},
        scaler=scaler,
    )

    assert payload["amp_scaler_state_dict"] == scaler.state_dict()


def test_history_upgrade_adds_amp_skip_column_without_losing_rows(tmp_path):
    history_path = tmp_path / "history.csv"
    history_path.write_text(
        "epoch,train_loss\n1,0.5\n",
        encoding="utf-8",
    )

    _upgrade_history_fields(
        history_path, ("epoch", "train_loss", "skipped_amp_updates")
    )

    with history_path.open("r", encoding="utf-8", newline="") as history_file:
        reader = csv.DictReader(history_file)
        rows = list(reader)
        assert reader.fieldnames == ["epoch", "train_loss", "skipped_amp_updates"]
    assert rows == [
        {"epoch": "1", "train_loss": "0.5", "skipped_amp_updates": ""}
    ]
