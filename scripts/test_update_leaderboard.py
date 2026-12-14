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


def test_leaderboard_upsert_accepts_legacy_header_and_policy_only(tmp_path):
    path = tmp_path / "leaderboard_submissions.csv"
    path.write_text(
        "submission_id,run_id,proxy_score_6,val_score_30,public_lb_score\n"
        "sub01,run_a,,,0.07414\n",
        encoding="utf-8",
    )
    row = {"submission_id": "sub02", "policy": "Single Best"}
    rows = upsert_leaderboard(path, row)
    assert rows[0]["run_id"] == "run_a"
    assert rows[0]["public_lb_score"] == "0.07414"
    assert rows[1]["policy"] == "Single Best"
    assert rows[1]["run_id"] == ""

    rows_with_run = upsert_leaderboard(path, {**row, "run_id": "run_b"})
    assert rows_with_run[1]["run_id"] == "run_b"
    assert upsert_leaderboard(path, row) == rows_with_run


def test_leaderboard_keeps_multiple_policies_in_one_notebook(tmp_path):
    path = tmp_path / "leaderboard_submissions.csv"
    first = {"submission_id": "sub07-1", "policy": "Ensemble 80/20", "execution_status": "timeout"}
    second = {**first, "policy": "Ensemble 90/10"}
    upsert_leaderboard(path, first)
    rows = upsert_leaderboard(path, second)

    assert len(rows) == 2
    assert upsert_leaderboard(path, first) == rows
    assert {row["policy"] for row in rows} == {"Ensemble 80/20", "Ensemble 90/10"}
    assert {row["public_lb_score"] for row in rows} == {""}
