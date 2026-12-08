"""Unit tests for DAgger collection/training helpers and CLI."""

from __future__ import annotations

import pytest

from src.training.train_dagger import (
    _select_dagger_scenarios,
    build_arg_parser,
    default_beta_for_round,
)


def test_default_beta_schedule_matches_plan() -> None:
    assert default_beta_for_round(1) == pytest.approx(0.7)
    assert default_beta_for_round(2) == pytest.approx(0.4)
    assert default_beta_for_round(3) == pytest.approx(0.15)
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
