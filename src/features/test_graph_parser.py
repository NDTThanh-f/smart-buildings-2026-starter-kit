from pathlib import Path

import numpy as np
import pytest

from src.features.graph_parser import (
    AHU_FEATURE_NAMES,
    PLANT_FEATURE_NAMES,
    ZONE_FEATURE_NAMES,
    BuildingGraphParser,
    _geometry_priors,
)


def _metadata(zone_map=None):
    observation_fields = []
    for zone_id in ("vav_1", "vav_2"):
        observation_fields.extend(
            f"{zone_id}_{field}"
            for field in (
                "zone_air_temperature_sensor",
                "zone_air_heating_temperature_setpoint_sensor",
                "zone_air_cooling_temperature_setpoint_sensor",
                "supply_air_flowrate_setpoint",
                "supply_air_damper_percentage_command",
                "reheat_valve_percentage_command",
            )
        )
    observation_fields.extend(
        f"ahu_1_{field}"
        for field in (
            "supply_air_temperature_sensor",
            "supply_air_temperature_setpoint",
            "supply_air_static_pressure_sensor",
            "supply_air_static_pressure_setpoint",
            "supply_air_flowrate_sensor",
            "supply_air_flowrate_setpoint",
            "outside_air_temperature_sensor",
            "cooling_request_count",
            "recirculation_percentage_command",
            "supply_fan_run_command",
        )
    )
    observation_fields.extend(
        (
            "hws_supply_water_temperature_sensor",
            "comfort_mode_now",
            "comfort_mode_soon",
            "num_occupants",
            "hod_cos_000",
            "hod_sin_000",
            "dow_cos_000",
            "dow_sin_000",
            "hws_differential_pressure_sensor",
        )
    )
    return {
        "n_continuous_action": 9,
        "n_discrete_action": 2,
        "observation_field_names": observation_fields,
        "temp_indices": [4],
        "pressure_indices": [1, 7],
        "recirculation_indices": [6],
        "water_indices": [3],
        "zone_action_indices": {
            "vav_1": {
                "supply_air_damper_percentage_command": 0,
                "reheat_valve_percentage_command": 8,
            },
            "vav_2": {
                "supply_air_damper_percentage_command": 5,
                "reheat_valve_percentage_command": 2,
            },
        },
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "zone_map": zone_map,
        "observation_normalization_metadata": {
            "zone_air_temperature_sensor": {
                "sample_mean": 295.0,
                "sample_variance": 100.0,
                "sample_std": 10.0,
            }
        },
    }


def _zone_map():
    grid = np.full((8, 11), 2.0)
    grid[1:7, 1:6] = 0.0
    grid[1:3, 6] = 1.0
    grid[1:3, 7:9] = 0.0
    return grid


def _observation(meta):
    values = np.zeros(len(meta["observation_field_names"]), dtype=np.float32)
    values_by_suffix = {
        "zone_air_temperature_sensor": 295.0,
        "zone_air_heating_temperature_setpoint_sensor": 293.0,
        "zone_air_cooling_temperature_setpoint_sensor": 299.0,
        "supply_air_flowrate_setpoint": 0.4,
        "supply_air_damper_percentage_command": 0.5,
        "reheat_valve_percentage_command": 0.2,
        "supply_air_temperature_sensor": 289.0,
        "supply_air_temperature_setpoint": 291.0,
        "supply_air_static_pressure_sensor": 0.1,
        "supply_air_static_pressure_setpoint": 0.2,
        "supply_air_flowrate_sensor": 0.3,
        "supply_air_flowrate_setpoint": 0.4,
        "outside_air_temperature_sensor": 280.0,
        "cooling_request_count": 0.0,
        "recirculation_percentage_command": 0.6,
        "supply_fan_run_command": 1.0,
        "supply_water_temperature_sensor": 330.0,
        "comfort_mode_now": 1.0,
        "comfort_mode_soon": 0.0,
        "num_occupants": 0.25,
        "hod_cos_000": 1.0,
        "hod_sin_000": 0.0,
        "dow_cos_000": 0.5,
        "dow_sin_000": -0.5,
        "differential_pressure_sensor": 10.0,
    }
    for index, field_name in enumerate(meta["observation_field_names"]):
        suffix = next(
            (key for key in values_by_suffix if field_name.endswith(key)), None
        )
        if suffix is not None:
            values[index] = values_by_suffix[suffix]
    return values


def test_encodes_variable_nodes_geometry_and_interleaved_previous_actions():
    metadata = _metadata(_zone_map())
    parser = BuildingGraphParser()
    graph = parser.parse_metadata(metadata)
    previous_action = np.arange(9, dtype=np.float32) / 10.0

    tensors = parser.encode_step(_observation(metadata), previous_action)

    assert tensors.x_zone.shape == (2, len(ZONE_FEATURE_NAMES))
    assert tensors.x_ahu.shape == (1, len(AHU_FEATURE_NAMES))
    assert tensors.x_plant.shape == (1, len(PLANT_FEATURE_NAMES))
    np.testing.assert_array_equal(tensors.mask, [True, True])
    assert graph.zone_ids == ("VAV_1", "VAV_2")
    np.testing.assert_array_equal(graph.zone_ahu_indices, [0, 0])
    np.testing.assert_allclose(graph.zone_area, [1.2, 1.0])
    np.testing.assert_allclose(tensors.x_zone[:, 0], [295.0, 295.0])
    assert tensors.x_ahu[0, 0] == pytest.approx(289.0)
    assert tensors.x_plant[0, 0] == pytest.approx(330.0)
    np.testing.assert_allclose(tensors.x_zone[:, 8:], [[0.0, 0.8], [0.5, 0.2]])
    np.testing.assert_allclose(tensors.x_ahu[0, 9:], [1.0, 0.4, 0.1, 0.6])
    np.testing.assert_allclose(
        tensors.x_plant[0, 4:], [1.0, 0.0, 0.5, -0.5, 0.3, 0.7, 0.0]
    )
    mapped_tensors = parser.encode_step(
        _observation(metadata), {"continuous_action": previous_action}
    )
    np.testing.assert_array_equal(mapped_tensors.x_zone, tensors.x_zone)


def test_converts_z_score_temperature_to_kelvin():
    metadata = _metadata(_zone_map())
    observation = _observation(metadata)
    temperature_index = metadata["observation_field_names"].index(
        "vav_1_zone_air_temperature_sensor"
    )
    observation[temperature_index] = 0.0

    tensors = BuildingGraphParser()
    tensors.parse_metadata(metadata)
    encoded = tensors.encode_step(observation, None)

    assert encoded.x_zone[0, 0] == pytest.approx(295.0)


def test_initial_previous_actions_are_reconstructed_from_normalization_metadata():
    metadata = _metadata(_zone_map())
    metadata["observation_normalization_metadata"][
        "supply_air_temperature_setpoint"
    ] = {"sample_mean": 291.0, "sample_std": 5.0}
    metadata["action_normalization_metadata"] = {
        "supply_air_damper_percentage_command": {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "reheat_valve_percentage_command": {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "ahu_1_supply_air_temperature_setpoint": {
            "min_native_value": 285.0,
            "max_native_value": 305.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "ahu_1_supply_air_static_pressure_setpoint": {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "ahu_1_recirculation_percentage_command": {
            "min_native_value": 0.0,
            "max_native_value": 1.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "supply_water_temperature_setpoint": {
            "min_native_value": 310.0,
            "max_native_value": 350.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
        "differential_pressure_setpoint": {
            "min_native_value": 0.0,
            "max_native_value": 20.0,
            "min_normalized_value": -1.0,
            "max_normalized_value": 1.0,
        },
    }
    observation = _observation(metadata)
    temperature_setpoint_index = metadata["observation_field_names"].index(
        "ahu_1_supply_air_temperature_setpoint"
    )
    observation[temperature_setpoint_index] = 0.0
    parser = BuildingGraphParser()
    parser.parse_metadata(metadata)

    encoded = parser.encode_step(observation, None)

    np.testing.assert_allclose(encoded.x_zone[:, 8:], [[0.0, -0.6], [0.0, -0.6]])
    np.testing.assert_allclose(
        encoded.x_ahu[0, 10:], [-0.4, -0.6, 0.2], atol=1e-6
    )
    assert encoded.x_ahu[0, 1] == pytest.approx(291.0)
    np.testing.assert_allclose(encoded.x_plant[0, 8:], [0.0, 0.0, 1.0])

    damper_index = metadata["observation_field_names"].index(
        "vav_1_supply_air_damper_percentage_command"
    )
    over_range = observation.copy()
    over_range[damper_index] = 2.0
    clipped = parser.encode_step(over_range, None)
    assert clipped.x_zone[0, 8] == 1.0


def test_initial_previous_actions_default_to_zero_without_matching_metadata():
    metadata = _metadata(_zone_map())
    observation = _observation(metadata)
    parser = BuildingGraphParser()
    parser.parse_metadata(metadata)

    encoded = parser.encode_step(observation, None)

    np.testing.assert_array_equal(encoded.x_zone[:, 8:], np.zeros((2, 2)))
    np.testing.assert_array_equal(encoded.x_ahu[0, 10:], np.zeros(3))
    np.testing.assert_array_equal(encoded.x_plant[0, 8:], [0.0, 0.0, 1.0])


def test_mixed_numbered_and_non_numbered_zone_ids_use_geometry_fallback(caplog):
    area, ua = _geometry_priors(_zone_map(), ("VAV_2", "VAV_A"))

    np.testing.assert_array_equal(area, [55.0, 55.0])
    np.testing.assert_array_equal(ua, [18.0, 18.0])
    assert "non-numbered VAV IDs" in caplog.text


def test_real_scenario_metadata_and_environment_observations_encode():
    scenario_root = (
        Path(__file__).resolve().parents[2]
        / "smart_buildings"
        / "training_scenarios"
        / "building_train_1"
    )
    config_path = next(scenario_root.glob("*/config.gin"), None)
    if config_path is None:
        pytest.skip(f"No building_train_1 scenario config found under {scenario_root}")

    import gin

    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
    )

    env = load_hybrid_environment(config_path)
    try:
        meta = create_building_meta_data(env, config_path.parent)
        parser = BuildingGraphParser()
        graph = parser.parse_metadata(meta)
        observation, _ = env.reset()
        action_spec = env.action_spec()
        action = {
            "continuous_action": np.zeros(
                action_spec["continuous_action"].shape, dtype=np.float32
            ),
            "discrete_action": np.asarray(
                action_spec["discrete_action"].low, dtype=np.int32
            ),
        }

        initial_encoded = parser.encode_step(observation, None)
        next_observation, _, _, _, _ = env.step(action)
        encoded = parser.encode_step(next_observation, action)

        assert encoded.x_zone.shape[0] == len(graph.zone_ids)
        assert encoded.x_ahu.shape[0] == len(graph.ahu_ids)
        assert encoded.x_plant.shape == (1, len(PLANT_FEATURE_NAMES))
        assert encoded.x_plant[0, -1] == 0.0
        assert initial_encoded.x_plant[0, -1] == 1.0
        assert np.all(np.isfinite(encoded.x_zone))
        assert np.all(np.isfinite(encoded.x_ahu))
        assert np.all(np.isfinite(encoded.x_plant))
    finally:
        gin.clear_config()


def test_zone_assignment_accepts_zero_numbered_room():
    metadata = _metadata()
    metadata["zone_action_indices"]["vav_0"] = metadata["zone_action_indices"].pop(
        "vav_1"
    )
    metadata["observation_field_names"] = [
        field.replace("vav_1_", "vav_0_")
        for field in metadata["observation_field_names"]
    ]
    metadata["ahu_zone_assignments"] = {"ahu_1": ["room_0", "room_2"]}

    graph = BuildingGraphParser().parse_metadata(metadata)

    assert graph.zone_ids == ("VAV_0", "VAV_2")
    np.testing.assert_array_equal(graph.zone_ahu_indices, [0, 0])


def test_missing_zone_map_uses_explicit_fallback_priors(caplog):
    metadata = _metadata()
    parser = BuildingGraphParser()

    graph = parser.parse_metadata(metadata)

    np.testing.assert_array_equal(graph.zone_area, [55.0, 55.0])
    np.testing.assert_array_equal(graph.zone_ua, [18.0, 18.0])
    assert "zone_map is missing" in caplog.text


def test_zone_map_component_mismatch_uses_reported_fallback(caplog):
    metadata = _metadata(np.zeros((3, 3), dtype=np.float32))

    graph = BuildingGraphParser().parse_metadata(metadata)

    np.testing.assert_array_equal(graph.zone_area, [55.0, 55.0])
    assert "connected rooms for 2 VAVs" in caplog.text


def test_missing_optional_observations_are_reported_and_zero_filled(caplog):
    metadata = _metadata(_zone_map())
    omitted_fields = {
        "ahu_1_outside_air_temperature_sensor",
        "ahu_1_supply_fan_run_command",
        "comfort_mode_now",
        "comfort_mode_soon",
        "num_occupants",
        "hod_cos_000",
        "hod_sin_000",
        "dow_cos_000",
        "dow_sin_000",
    }
    metadata["observation_field_names"] = [
        name
        for name in metadata["observation_field_names"]
        if name not in omitted_fields
    ]
    parser = BuildingGraphParser()
    parser.parse_metadata(metadata)

    tensors = parser.encode_step(_observation(metadata), None)

    assert tensors.x_ahu[0, 6] == 0.0
    assert tensors.x_ahu[0, 9] == 0.0
    np.testing.assert_array_equal(tensors.x_plant[0, 1:8], np.zeros(7))
    assert "its feature will be zero" in caplog.text


def test_rejects_action_indices_that_do_not_partition_continuous_actions():
    metadata = _metadata(_zone_map())
    metadata["temp_indices"] = [0]

    with pytest.raises(ValueError, match="partition continuous actions"):
        BuildingGraphParser().parse_metadata(metadata)


def test_rejects_observation_and_previous_action_shape_mismatches():
    metadata = _metadata(_zone_map())
    parser = BuildingGraphParser()
    parser.parse_metadata(metadata)

    with pytest.raises(ValueError, match="obs has shape"):
        parser.encode_step(np.zeros(1), None)
    with pytest.raises(ValueError, match="wrong length"):
        parser.encode_step(_observation(metadata), np.zeros(2))
    with pytest.raises(ValueError, match="non-finite"):
        parser.encode_step(
            _observation(metadata), np.full(metadata["n_continuous_action"], np.nan)
        )
