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
from src.training.train_distill import (
    _load_checkpoint,
    _BatchCollator,
    _checkpoint_payload,
    _pre_normalize_episodes,
    _student_model_config,
    _upgrade_history_fields,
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

    outputs = model(batch["x_zone"], batch["x_ahu"], batch["x_plant"], batch["mask"])
    loss, parts = compute_loss(outputs, batch, physics_weight=0.1)
    loss.backward()

    assert batch["x_zone"].shape == (2, 4, 1, len(ZONE_FEATURE_NAMES))
    assert batch["x_ahu"].shape == (2, 4, 1, len(AHU_FEATURE_NAMES))
    assert batch["x_plant"].shape == (2, 4, 1, len(PLANT_FEATURE_NAMES))
    for name in batch:
        assert torch.allclose(batch[name], optimized_batch[name])
    assert torch.isfinite(loss)
    assert all(torch.isfinite(value) for value in parts.values())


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
                "minimum_improvement": 0.8,
            },
        },
    }

    best_path = train(
        config=config,
        run_id=run_id,
        dataset_path=archive_path,
        output_dir=output_dir,
        device_name="cpu",
    )

    assert best_path.is_file()
    assert (output_dir / "last.pt").is_file()
    assert (output_dir / "history.csv").is_file()
    checkpoint = _load_checkpoint(best_path, torch.device("cpu"))
    assert checkpoint["run_id"] == run_id
    assert checkpoint["config"]["training"]["num_workers"] == 0
    assert (tmp_path / "artifacts" / "manifests" / f"{run_id}.json").is_file()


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
