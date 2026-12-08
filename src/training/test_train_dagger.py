"""Unit tests for DAgger collection/training helpers and CLI."""

from __future__ import annotations

import pytest

from src.training.train_dagger import (
    _select_dagger_scenarios,
    build_arg_parser,
    default_beta_for_round,
)


def test_default_beta_schedule() -> None:
    assert default_beta_for_round(1) == pytest.approx(0.5)
    assert default_beta_for_round(2) == pytest.approx(0.2)
    assert default_beta_for_round(3) == pytest.approx(0.0)
    assert default_beta_for_round(4) == pytest.approx(0.0)
    assert default_beta_for_round(5) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        default_beta_for_round(0)


def test_select_dagger_scenarios_is_deterministic_and_sorted() -> None:
    pairs = [(f"building_{500 + i}", "atlanta_1") for i in range(60)]
    round1_a = _select_dagger_scenarios(pairs, max_scenarios=16, seed=17, round_index=1)
    round1_b = _select_dagger_scenarios(pairs, max_scenarios=16, seed=17, round_index=1)
    round2 = _select_dagger_scenarios(pairs, max_scenarios=16, seed=17, round_index=2)

    assert len(round1_a) == 16
    assert round1_a == round1_b
    assert round1_a != round2
    assert len(set(round1_a)) == 16


def test_select_dagger_scenarios_prioritizes_and_requires_scenarios() -> None:
    pairs = [
        ("building_0500", "atlanta_1"),
        ("building_0501", "fairbanks_1"),
        ("building_0502", "denver_1"),
        ("building_0503", "fairbanks_2"),
        ("building_0504", "phoenix_1"),
        ("building_0505", "singapore_1"),
    ]

    selected = _select_dagger_scenarios(
        pairs,
        max_scenarios=4,
        seed=17,
        round_index=1,
        priority_weathers=["fairbanks"],
        required_scenarios=["building_0500/atlanta_1"],
    )

    assert len(selected) == 4
    assert ("building_0500", "atlanta_1") in selected
    assert sum(weather.startswith("fairbanks") for _, weather in selected) >= 1
    assert selected == sorted(selected)


@pytest.mark.parametrize(
    ("required_scenarios", "max_scenarios", "message"),
    [
        (["missing/fairbanks_1"], 2, "not found"),
        (
            ["building_0500/atlanta_1", "building_0501/fairbanks_1"],
            1,
            "exceed max_scenarios",
        ),
        (["malformed"], 2, "expected 'building_id/weather'"),
    ],
)
def test_select_dagger_scenarios_rejects_invalid_requirements(
    required_scenarios, max_scenarios, message
) -> None:
    pairs = [
        ("building_0500", "atlanta_1"),
        ("building_0501", "fairbanks_1"),
        ("building_0502", "denver_1"),
    ]
    with pytest.raises(ValueError, match=message):
        _select_dagger_scenarios(
            pairs,
            max_scenarios=max_scenarios,
            seed=17,
            round_index=1,
            required_scenarios=required_scenarios,
        )


def test_dagger_cli_parses_collect_and_train() -> None:
    parser = build_arg_parser()
    collect_args = parser.parse_args(
        [
            "collect",
            "--run-id",
            "tv2_gru_ctx_dagger",
            "--round",
            "1",
            "--checkpoint",
            "checkpoints/best.pt",
            "--session-id",
            "k0",
            "--shard-index",
            "0",
            "--total-shards",
            "4",
        ]
    )
    assert collect_args.command == "collect"
    assert collect_args.round == 1
    assert collect_args.total_shards == 4
    assert collect_args.quota_cycle == "cycle_1_d1_d5"
    assert collect_args.priority_weathers == ["fairbanks"]
    assert collect_args.required_scenarios == []

    train_args = parser.parse_args(
        [
            "train",
            "--run-id",
            "tv2_gru_ctx_dagger",
            "--round",
            "1",
            "--dataset-paths",
            "data/rollouts",
            "data/tv2/dagger/r1",
            "--init-checkpoint",
            "checkpoints/best.pt",
            "--epochs",
            "5",
        ]
    )
    assert train_args.command == "train"
    assert len(train_args.dataset_paths) == 2
    assert train_args.epochs == 5
    assert train_args.owner is None
    assert train_args.seed is None
