from pathlib import Path

import numpy as np

from src.features.graph_parser import BuildingGraphParser, PLANT_FEATURE_NAMES


def _observation_for_metadata(meta):
    fields = meta["observation_field_names"]
    normalization = meta["observation_normalization_metadata"]
    observation = np.zeros(len(fields), dtype=np.float32)

    for index, field in enumerate(fields):
        normalized = any(
            field.casefold().endswith(key.casefold()) for key in normalization
        )
        if "temperature" in field.casefold() and not normalized:
            observation[index] = 330.0 if "water" in field.casefold() else 295.0

    return observation


def test_parser_handles_metadata_for_all_six_training_buildings():
    scenario_root = (
        Path(__file__).resolve().parents[2]
        / "smart_buildings"
        / "training_scenarios"
    )
    building_dirs = sorted(scenario_root.glob("building_train_*"))
    assert len(building_dirs) == 6

    import gin

    from smart_buildings.evaluate import (
        create_building_meta_data,
        load_hybrid_environment,
    )

    try:
        for building_dir in building_dirs:
            config_paths = sorted(building_dir.glob("*/config.gin"))
            assert config_paths, f"No scenario config found under {building_dir}"
            config_path = config_paths[0]

            env = load_hybrid_environment(config_path)
            meta = create_building_meta_data(env, config_path.parent)
            parser = BuildingGraphParser()
            graph = parser.parse_metadata(meta)
            observation = _observation_for_metadata(meta)

            initial_encoded = parser.encode_step(observation, None)
            encoded = parser.encode_step(
                observation,
                np.zeros(meta["n_continuous_action"], dtype=np.float32),
            )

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
