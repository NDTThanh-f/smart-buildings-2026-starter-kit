import csv

import pytest

from scripts.update_leaderboard import upsert_leaderboard


def test_leaderboard_upsert_is_idempotent(tmp_path):
    path = tmp_path / "leaderboard_submissions.csv"
    row = {
        "submission_id": "sub01",
        "run_id": "pid_water_smoke_20261130_2226",
        "proxy_score_6": "",
        "val_score_30": "",
        "public_lb_score": "0.07414",
    }

    first = upsert_leaderboard(path, row)
    second = upsert_leaderboard(path, row)

    assert first == second
    assert len(second) == 1
    with path.open("r", encoding="utf-8", newline="") as f:
        assert len(list(csv.DictReader(f))) == 1


def test_leaderboard_upsert_rejects_conflict(tmp_path):
    path = tmp_path / "leaderboard_submissions.csv"
    original = {
        "submission_id": "sub01",
        "run_id": "pid_water_smoke_20261130_2226",
        "proxy_score_6": "",
        "val_score_30": "",
        "public_lb_score": "0.07414",
    }
    upsert_leaderboard(path, original)

    conflicting = dict(original)
    conflicting["public_lb_score"] = "0.08000"
    with pytest.raises(ValueError, match="Conflicting rows"):
        upsert_leaderboard(path, conflicting)