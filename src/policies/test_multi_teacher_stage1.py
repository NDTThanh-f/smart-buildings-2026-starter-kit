"""Unit tests for Stage 1 (TV2) modules: teachers, synthetic env audit, and benchmark."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.run_benchmark import (
    PROXY_6_SCENARIOS,
    build_shard_path,
    select_shard,
    upsert_per_scenario_results,
    write_shard_csv,
)
from scripts.run_benchmark import (
    main as run_benchmark_main,
)
from src.policies.multi_teacher_oracle import (
    MultiTeacherOracle,
    V28Lookahead,
    V28Reactive,
)
from src.utils.generate_synthetic_envs import (
    audit_training_buildings,
    select_weather_pairings,
)
from src.utils.manifest import VAL_BUILDING_IDS


def _dummy_metadata() -> dict:
    fields = []
    for vav in ("VAV_1", "VAV_2"):
        fields.extend(
            f"{vav}_{name}"
            for name in (
                "zone_air_temperature_sensor",
                "zone_air_heating_temperature_setpoint_sensor",
                "zone_air_cooling_temperature_setpoint_sensor",
                "supply_air_flowrate_setpoint",
                "supply_air_damper_percentage_command",
                "reheat_valve_percentage_command",
            )
        )
    fields.extend(
        f"ahu_1_{name}"
        for name in (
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
    fields.extend(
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
    zone_map = np.full((12, 12), -1, dtype=float)
    zone_map[1:5, 1:5] = 1
    zone_map[1:5, 6:10] = 2

    return {
        "n_continuous_action": 9,
        "n_discrete_action": 2,
        "observation_field_names": fields,
        "temp_indices": [0],
        "pressure_indices": [1, 4],
        "recirculation_indices": [2],
        "water_indices": [3],
        "zone_action_indices": {
            "VAV_1": {
                "supply_air_damper_percentage_command": 5,
                "reheat_valve_percentage_command": 6,
            },
            "VAV_2": {
                "supply_air_damper_percentage_command": 7,
                "reheat_valve_percentage_command": 8,
            },
        },
        "ahu_zone_assignments": {"ahu_1": ["room_1", "room_2"]},
        "zone_map": zone_map,
        "comfort_temp_window": (294.15, 297.15),
        "eco_temp_window": (288.15, 302.15),
        "morning_start_hour": 6,
        "evening_start_hour": 19,
        "observation_normalization_metadata": {},
        "action_normalization_metadata": {},
    }


def _dummy_obs(
    meta: dict,
    zone_temps=(295.0, 295.5),
    outside=290.0,
    water=345.0,
    comfort_now=1.0,
    comfort_soon=None,
    occupants=2.0,
    hour=10.0,
) -> np.ndarray:
    names = meta["observation_field_names"]
    obs = np.zeros(len(names), dtype=float)
    idx = {n: i for i, n in enumerate(names)}
    for k, zt in enumerate(zone_temps, start=1):
        obs[idx[f"VAV_{k}_zone_air_temperature_sensor"]] = zt
        obs[idx[f"VAV_{k}_zone_air_heating_temperature_setpoint_sensor"]] = 294.15
        obs[idx[f"VAV_{k}_zone_air_cooling_temperature_setpoint_sensor"]] = 297.15
        obs[idx[f"VAV_{k}_supply_air_flowrate_setpoint"]] = 1.5
    obs[idx["ahu_1_outside_air_temperature_sensor"]] = outside
    obs[idx["ahu_1_supply_air_temperature_sensor"]] = 290.0
    obs[idx["hws_supply_water_temperature_sensor"]] = water
    obs[idx["comfort_mode_now"]] = comfort_now
    obs[idx["comfort_mode_soon"]] = (
        comfort_now if comfort_soon is None else comfort_soon
    )
    obs[idx["num_occupants"]] = occupants
    ang = 2.0 * np.pi * hour / 24.0
    obs[idx["hod_cos_000"]] = np.cos(ang)
    obs[idx["hod_sin_000"]] = np.sin(ang)
    obs[idx["dow_cos_000"]] = 1.0
    obs[idx["dow_sin_000"]] = 0.0
    return obs


def test_teachers_and_oracle_rollout_contracts():
    meta = _dummy_metadata()
    spec = {
        "continuous_action": SimpleNamespace(shape=(9,)),
        "discrete_action": SimpleNamespace(shape=(2,)),
    }
    for cls in (V28Reactive, V28Lookahead, MultiTeacherOracle):
        policy = cls(meta, spec)
        for step in range(36):
            obs = _dummy_obs(
                meta,
                zone_temps=(292.0 + 0.1 * step, 298.5 - 0.05 * step),
                outside=285.0 + 0.2 * step,
                comfort_now=1.0,
                occupants=3.0,
                hour=8.0 + step / 12.0,
            )
            act = policy.get_action(obs)
            cont = act["continuous_action"]
            disc = act["discrete_action"]
            assert cont.dtype == np.float32 and cont.shape == (9,)
            assert disc.dtype == np.int32 and disc.shape == (2,)
            assert np.all(np.isfinite(cont)) and np.all(np.isfinite(disc))
            assert np.all((cont >= -1.0) & (cont <= 1.0))
            assert np.all((disc == 0) | (disc == 1))


def test_reactive_forgetting_empty_pump_and_88_valve_cutoff():
    lam = V28Reactive._adaptive_forgetting(
        np.array([0.01, 0.40]),
        np.array([0.01, 0.05]),
    )
    assert np.all((lam >= V28Reactive.LAMBDA_MIN) & (lam <= V28Reactive.LAMBDA_MAX))
    assert lam[0] > lam[1]

    meta = _dummy_metadata()
    policy = V28Reactive(meta)
    # Trigger confirmed empty during eco hours
    obs_empty = _dummy_obs(meta, comfort_now=0.0, occupants=0.0, hour=22.0)
    act = policy.get_action(obs_empty)
    assert policy.is_confirmed_empty is True
    assert act["discrete_action"][-1] == 0
    assert act["continuous_action"][meta["pressure_indices"][-1]] == pytest.approx(-1.0)

    # 88% valve cutoff: when last_valve_max > 0.88 and tank is discharging, switch to charging
    policy.is_confirmed_empty = False
    policy.hot_storage_charging = False
    policy.dispatch_reheat_w = 500.0
    policy.last_valve_max = 0.91
    tgt = policy._water_target(water_obs=345.0, water_valid=True)
    assert tgt == policy.HOT_STORAGE_HIGH_K
    assert policy.hot_storage_charging is True


def test_lookahead_falls_back_when_error_high():
    meta = _dummy_metadata()
    policy = V28Lookahead(meta)
    obs = _dummy_obs(meta)
    policy.step_count = 40
    policy.forecast_12_error = 0.50  # > 0.12 threshold
    temp = np.array([295.0, 295.5])
    policy.slow_temperature = temp.copy()
    low_la, high_la, _ = policy._band(obs, temp)
    assert policy.lookahead_active_last_step is False

    # Compare directly against V28Reactive with identical state
    ref = V28Reactive(meta)
    ref.step_count = 40
    low_re, high_re, _ = ref._band(obs, np.array([295.0, 295.5]))
    assert np.allclose(low_la, low_re)
    assert np.allclose(high_la, high_re)


def test_lookahead_skips_rollout_when_schedule_says_unoccupied(monkeypatch):
    meta = _dummy_metadata()
    policy = V28Lookahead(meta)
    obs = _dummy_obs(
        meta,
        comfort_now=0.0,
        comfort_soon=0.0,
        hour=10.0,
    )
    # These cyclic values must not override the schedule sensors.
    indices = {name: i for i, name in enumerate(meta["observation_field_names"])}
    obs[indices["dow_cos_000"]] = 0.0
    obs[indices["dow_sin_000"]] = 1.0

    def unexpected_rollout(*args, **kwargs):
        pytest.fail("Lookahead should not run when both schedule flags are false")

    monkeypatch.setattr(policy, "_rollout_free_drift_12", unexpected_rollout)
    policy._band(obs, np.array([295.0, 295.5]))

    assert policy.lookahead_active_last_step is False
    assert not policy._pending_12_step_hindcasts


def test_rollout_tracks_only_open_comfort_steps():
    meta = _dummy_metadata()
    policy = V28Lookahead(meta)
    policy._free_drift = lambda temp, outside, mode, observer_mode: np.ones_like(temp)
    temp = np.array([295.0, 296.0])
    outside = np.array([290.0, 290.0])

    _, min_at_close, max_at_close = policy._rollout_free_drift_12(
        temp, outside, 18.0, now=True, soon=False
    )
    assert np.allclose(min_at_close, temp + 1.0)
    assert np.allclose(max_at_close, temp + 11.0)

    _, min_before_open, max_before_open = policy._rollout_free_drift_12(
        temp, outside, 5.5, now=False, soon=True
    )
    assert np.allclose(min_before_open, temp + 6.0)
    assert np.allclose(max_before_open, temp + 12.0)


def test_lookahead_hindcast_uses_frozen_model_and_updates_error_ema():
    meta = _dummy_metadata()
    policy = V28Lookahead(meta)
    temp = np.array([295.0, 295.5])
    policy.slow_temperature = temp.copy()
    policy.ref_theta.fill(0.0)
    policy.ref_residual.fill(0.0)
    action_record = {
        "outside": np.full(policy.n_zones, 290.0),
        "mode": True,
        "slow": temp.copy(),
        "conductance": np.full(policy.n_zones, 10.0),
        "supply": np.full(policy.n_zones, 290.0),
        "reheat": np.zeros(policy.n_zones),
    }

    policy._start_12_step_hindcast(temp)
    policy.ref_theta[:, 0] = 100.0
    for _ in range(policy.LOOKAHEAD_STEPS):
        policy._advance_12_step_hindcasts(action_record, temp + 0.2)

    assert policy.forecast_12_error == pytest.approx(0.2)
    assert policy.last_forecast_error_k == pytest.approx(0.2)
    assert not policy._pending_12_step_hindcasts

    policy.ref_theta.fill(0.0)
    policy.ref_residual.fill(0.0)
    policy._start_12_step_hindcast(temp + 0.2)
    for _ in range(policy.LOOKAHEAD_STEPS):
        policy._advance_12_step_hindcasts(action_record, temp + 0.3)
    assert policy.forecast_12_error == pytest.approx(0.18)


def test_lookahead_hindcast_uses_transition_aligned_history_action(monkeypatch):
    meta = _dummy_metadata()
    policy = V28Lookahead(meta)
    policy.previous_observed = np.array([295.0, 295.5])
    actions = [{"conductance": np.array([float(i), float(i)])} for i in range(3)]
    policy.history.extend(actions)
    selected = []
    monkeypatch.setattr(
        policy,
        "_advance_12_step_hindcasts",
        lambda action, observed: selected.append(action),
    )
    monkeypatch.setattr(V28Reactive, "_learn", lambda self, observed: None)

    policy._learn(np.array([295.1, 295.6]))

    assert len(selected) == 1
    assert selected[0] is actions[-2]


def test_lookahead_precool_requires_cool_outside_and_preheat_requires_saturated_valve():
    meta = _dummy_metadata()
    obs_hot_outside = _dummy_obs(meta, outside=300.0)
    obs_cool_outside = _dummy_obs(meta, outside=290.0)
    temp = np.array([295.0, 295.5])

    hot_policy = V28Lookahead(meta)
    hot_policy.step_count = 40
    hot_policy.forecast_12_error = 0.0
    hot_policy._free_drift = lambda t, outside, mode, observer_mode: np.ones_like(t)
    _, hot_high, _ = hot_policy._band(obs_hot_outside, temp)
    hot_reference = V28Reactive(meta)
    _, reference_high, _ = hot_reference._band(obs_hot_outside, temp)
    assert np.allclose(hot_high, reference_high)

    marginal_outside_policy = V28Lookahead(meta)
    marginal_outside_policy.step_count = 40
    marginal_outside_policy.forecast_12_error = 0.0
    marginal_outside_policy._free_drift = lambda t, outside, mode, observer_mode: (
        np.ones_like(t)
    )
    marginal_obs = _dummy_obs(meta, outside=293.25)
    marginal_temp = np.array([295.0, 295.0])
    _, marginal_high, _ = marginal_outside_policy._band(marginal_obs, marginal_temp)
    marginal_reference = V28Reactive(meta)
    _, marginal_reference_high, _ = marginal_reference._band(
        marginal_obs, marginal_temp
    )
    assert np.allclose(marginal_high, marginal_reference_high)

    cool_policy = V28Lookahead(meta)
    cool_policy.step_count = 40
    cool_policy.forecast_12_error = 0.0
    cool_policy._free_drift = lambda t, outside, mode, observer_mode: np.ones_like(t)
    _, cool_high, _ = cool_policy._band(obs_cool_outside, temp)
    assert np.all(cool_high < reference_high)

    preopen_obs = _dummy_obs(
        meta,
        comfort_now=0.0,
        comfort_soon=1.0,
        hour=5.5,
    )
    preopen_policy = V28Lookahead(meta)
    preopen_policy.step_count = 40
    preopen_policy.forecast_12_error = 0.0
    preopen_policy.last_valve_max = 1.0
    preopen_policy.slow_temperature = temp.copy()
    preopen_policy._free_drift = lambda t, outside, mode, observer_mode: (
        -np.ones_like(t)
    )
    preopen_low, _, _ = preopen_policy._band(preopen_obs, temp)
    preopen_reference = V28Reactive(meta)
    preopen_reference.slow_temperature = temp.copy()
    reference_low, _, _ = preopen_reference._band(preopen_obs, temp)
    assert np.all(preopen_low > reference_low)

    occupied_policy = V28Lookahead(meta)
    occupied_policy.step_count = 40
    occupied_policy.forecast_12_error = 0.0
    occupied_policy._free_drift = lambda t, outside, mode, observer_mode: (
        -np.ones_like(t)
    )
    no_valve_low, _, _ = occupied_policy._band(obs_hot_outside, temp)
    occupied_policy = V28Lookahead(meta)
    occupied_policy.step_count = 40
    occupied_policy.forecast_12_error = 0.0
    occupied_policy.last_valve_max = 0.9
    occupied_policy._free_drift = lambda t, outside, mode, observer_mode: (
        -np.ones_like(t)
    )
    saturated_valve_low, _, _ = occupied_policy._band(obs_hot_outside, temp)
    assert np.all(saturated_valve_low > no_valve_low)


def test_oracle_copies_selected_teacher_history_without_sharing_arrays():
    meta = _dummy_metadata()
    oracle = MultiTeacherOracle(meta)
    obs = _dummy_obs(meta)

    _, info = oracle.get_action_with_info(obs)
    assert np.isfinite(info["reactive_projected_cost"])
    assert np.isfinite(info["lookahead_projected_cost"])
    winner = (
        oracle.reactive if info["selected_teacher"] == "reactive" else oracle.lookahead
    )
    loser = oracle.lookahead if winner is oracle.reactive else oracle.reactive

    for key, value in winner.history[-1].items():
        if isinstance(value, np.ndarray):
            assert np.array_equal(value, loser.history[-1][key])
            assert not np.shares_memory(value, loser.history[-1][key])

    original = winner.history[-1]["reheat"].copy()
    loser.history[-1]["reheat"][:] = 0.0
    assert np.array_equal(winner.history[-1]["reheat"], original)


def test_oracle_records_student_command_in_both_teacher_histories():
    meta = _dummy_metadata()
    oracle = MultiTeacherOracle(meta)
    obs = _dummy_obs(meta)
    oracle.get_action_with_info(obs)
    applied = {
        "continuous_action": np.ones(9, dtype=np.float32),
        "discrete_action": np.ones(2, dtype=np.int32),
    }

    oracle.record_executed_action(obs, applied, from_teacher=False)
    reactive = oracle.reactive.history[-1]
    lookahead = oracle.lookahead.history[-1]
    for key in ("conductance", "supply", "reheat"):
        assert np.all(reactive[key] > 0)
        np.testing.assert_array_equal(reactive[key], lookahead[key])
        assert not np.shares_memory(reactive[key], lookahead[key])
    assert oracle.reactive.last_valve_max == oracle.lookahead.last_valve_max == 1.0

    applied["discrete_action"].fill(0)
    oracle.record_executed_action(obs, applied, from_teacher=False)
    for teacher in (oracle.reactive, oracle.lookahead):
        assert not teacher.history[-1]["conductance"].any()
        assert not teacher.history[-1]["reheat"].any()


def test_oracle_requires_three_percent_projected_cost_improvement(monkeypatch):
    oracle = MultiTeacherOracle(_dummy_metadata())
    oracle.lookahead.is_confirmed_empty = False
    oracle.lookahead.lookahead_active_last_step = True
    oracle.lookahead.last_forecast_error_k = 0.0
    reactive_action = {"continuous_action": np.zeros(9), "discrete_action": np.ones(2)}
    lookahead_action = {"continuous_action": np.zeros(9), "discrete_action": np.ones(2)}

    def projected_cost(_obs, _action, teacher):
        return 100.0 if teacher is oracle.reactive else 96.0

    monkeypatch.setattr(oracle, "_projected_action_cost", projected_cost)
    chosen, reactive_cost, lookahead_cost = oracle.select_teacher(
        _dummy_obs(_dummy_metadata()),
        act_reactive=reactive_action,
        act_lookahead=lookahead_action,
    )
    assert chosen == "lookahead"
    assert reactive_cost == 100.0
    assert lookahead_cost == 96.0

    monkeypatch.setattr(
        oracle,
        "_projected_action_cost",
        lambda _obs, _action, teacher: 100.0 if teacher is oracle.reactive else 97.0,
    )
    chosen, _, _ = oracle.select_teacher(
        _dummy_obs(_dummy_metadata()),
        act_reactive=reactive_action,
        act_lookahead=lookahead_action,
    )
    assert chosen == "reactive"


def test_projected_action_cost_proxy_is_finite():
    meta = _dummy_metadata()
    obs = _dummy_obs(meta)
    oracle = MultiTeacherOracle(meta)
    action = oracle.reactive.get_action(obs)

    proxies = oracle._decoded_action_proxy(obs, action, oracle.reactive)
    cost = oracle._projected_action_cost(obs, action, oracle.reactive)

    assert all(np.isfinite(value) and value >= 0.0 for value in proxies)
    assert np.isfinite(cost) and cost >= 0.0


def test_audit_overlap_and_weather_pairings():
    train_ids = [f"building_{s:04d}" for s in range(500, 560)]
    assert audit_training_buildings(train_ids) == 0

    with pytest.raises(AssertionError):
        audit_training_buildings(train_ids + [next(iter(VAL_BUILDING_IDS))])

    presets = [
        f"{st}_{i}"
        for i in (1, 2)
        for st in ("atlanta", "denver", "fairbanks", "phoenix", "singapore")
    ]
    pairs = select_weather_pairings(
        train_ids, weather_presets=presets, weathers_per_building=1
    )
    assert len(pairs) == 60
    assert len({b for b, _ in pairs}) == 60


def test_proxy6_sharding_and_upsert(tmp_path: Path):
    assert len(PROXY_6_SCENARIOS) == 6
    assert {b for b, _ in PROXY_6_SCENARIOS} == VAL_BUILDING_IDS
    stations = {w.rsplit("_", 1)[0] for _, w in PROXY_6_SCENARIOS}
    assert stations == {"atlanta", "denver", "fairbanks", "phoenix", "singapore"}

    shard0 = select_shard(list(PROXY_6_SCENARIOS), shard_index=0, total_shards=2)
    shard1 = select_shard(list(PROXY_6_SCENARIOS), shard_index=1, total_shards=2)
    assert len(shard0) == 3 and len(shard1) == 3
    assert set(shard0).isdisjoint(set(shard1))
    assert shard0 == [
        ("building_train_1", "fairbanks_1"),
        ("building_train_2", "phoenix_6"),
        ("building_train_7", "atlanta_8"),
    ]
    assert shard1 == [
        ("building_train_4", "denver_2"),
        ("building_train_5", "singapore_4"),
        ("building_train_8", "phoenix_4"),
    ]

    s0_path = write_shard_csv(
        [
            {
                "run_id": "r1",
                "policy_id": "v28_reactive",
                "split_type": "proxy_6",
                "scenario_id": "building_train_1/fairbanks_1",
                "building_id": "building_train_1",
                "weather": "fairbanks_1",
                "total_steps": 8640,
                "total_reward": -100.0,
                "mean_reward": -100.0 / 8640,
                "abs_mean_reward": 100.0 / 8640,
                "productivity_regret": 50.0,
                "energy_cost": 30.0,
                "carbon_emission": 20.0,
                "inference_ms_per_step": 0.4,
                "wall_time_sec": 12.0,
                "nan_count": 0,
            }
        ],
        tmp_path / "shard_r1_0.csv",
    )
    out_csv = tmp_path / "per_scenario_results.csv"
    df1 = upsert_per_scenario_results([s0_path], out_csv)
    assert len(df1) == 1

    # Upsert same key with updated reward must replace instead of duplicate
    s1_path = write_shard_csv(
        [
            {
                "run_id": "r1",
                "policy_id": "v28_reactive",
                "split_type": "proxy_6",
                "scenario_id": "building_train_1/fairbanks_1",
                "building_id": "building_train_1",
                "weather": "fairbanks_1",
                "total_steps": 8640,
                "total_reward": -90.0,
                "mean_reward": -90.0 / 8640,
                "abs_mean_reward": 90.0 / 8640,
                "productivity_regret": 45.0,
                "energy_cost": 25.0,
                "carbon_emission": 20.0,
                "inference_ms_per_step": 0.35,
                "wall_time_sec": 11.0,
                "nan_count": 0,
            }
        ],
        tmp_path / "shard_r1_1.csv",
    )
    df2 = upsert_per_scenario_results([s1_path], out_csv)
    assert len(df2) == 1
    assert float(df2.iloc[0]["total_reward"]) == pytest.approx(-90.0)


def test_six_way_full30_sharding_and_unique_session_paths(tmp_path: Path):
    scenarios = [(f"building_{i:02d}", f"weather_{i:02d}") for i in range(30)]
    shards = [
        select_shard(scenarios, shard_index=index, total_shards=6) for index in range(6)
    ]

    assert [len(shard) for shard in shards] == [5] * 6
    flattened = [scenario for shard in shards for scenario in shard]
    assert len(set(flattened)) == 30
    assert set(flattened) == set(scenarios)

    paths = {
        build_shard_path(
            "full30_run",
            owner,
            f"s{session_index}",
            global_index,
            6,
            tmp_path,
        )
        for global_index, (owner, session_index) in enumerate(
            [("TV1", 0), ("TV1", 1), ("TV1", 2), ("TV2", 0), ("TV2", 1), ("TV2", 2)]
        )
    }
    assert len(paths) == 6
    assert all(path.name.startswith("shard_full30_run_") for path in paths)


def test_incomplete_full30_merge_fails_before_upsert(tmp_path: Path, monkeypatch):
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    incomplete_rows = [
        {
            "run_id": "incomplete_run",
            "policy_id": "multi_teacher_oracle",
            "split_type": "full_30",
            "scenario_id": f"building_{i:02d}/weather_{i:02d}",
            "building_id": f"building_{i:02d}",
            "weather": f"weather_{i:02d}",
            "total_steps": 8640,
            "total_reward": -1.0,
            "mean_reward": -1.0 / 8640,
            "abs_mean_reward": 1.0 / 8640,
            "productivity_regret": 0.1,
            "energy_cost": 0.1,
            "carbon_emission": 0.1,
            "inference_ms_per_step": 0.5,
            "wall_time_sec": 1.0,
            "nan_count": 0,
        }
        for i in range(29)
    ]
    write_shard_csv(
        incomplete_rows, shards_dir / "shard_incomplete_run_TV1_s0_s0of6.csv"
    )
    results_path = tmp_path / "results.csv"
    monkeypatch.setattr("scripts.run_benchmark.DEFAULT_SHARDS_DIR", shards_dir)
    monkeypatch.setattr("scripts.run_benchmark.DEFAULT_RESULTS_CSV", results_path)

    with pytest.raises(RuntimeError, match="29/30 unique scenarios"):
        run_benchmark_main(
            [
                "--run-id",
                "incomplete_run",
                "--split",
                "full_30",
                "--policies",
                "multi_teacher_oracle",
                "--merge-only",
            ]
        )

    assert not results_path.exists()


def test_write_shard_csv_refuses_to_replace_by_default(tmp_path: Path):
    shard_path = tmp_path / "shard.csv"
    write_shard_csv([], shard_path)

    with pytest.raises(FileExistsError):
        write_shard_csv([], shard_path)
