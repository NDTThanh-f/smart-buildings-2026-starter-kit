"""Safely upsert Kaggle submission rows into leaderboard_submissions.csv."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path
from typing import Any


LEGACY_COLUMNS = (
    "submission_id",
    "run_id",
    "proxy_score_6",
    "val_score_30",
    "public_lb_score",
)
POLICY_COLUMNS = ("submission_id", "policy", *LEGACY_COLUMNS[1:])
LEADERBOARD_COLUMNS = (*POLICY_COLUMNS, "execution_status")


def upsert_leaderboard(
    csv_path: str | Path,
    submission: dict[str, Any],
) -> list[dict[str, str]]:
    """Upsert a policy within a notebook without silently overwriting results."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    if path.exists():
        if path.stat().st_size:
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if tuple(reader.fieldnames or ()) not in (LEGACY_COLUMNS, POLICY_COLUMNS, LEADERBOARD_COLUMNS):
                    raise ValueError(
                        f"[Leaderboard] Invalid header in '{path}'. "
                        f"Expected {list(LEADERBOARD_COLUMNS)}."
                    )
                rows = [{"policy": "", "execution_status": "", **row} for row in reader]

    normalized = {
        column: "" if submission.get(column) is None else str(submission.get(column, ""))
        for column in LEADERBOARD_COLUMNS
    }
    submission_id = normalized["submission_id"].strip()
    policy = normalized["policy"].strip()
    run_id = normalized["run_id"].strip()
    if not submission_id or not (run_id or policy):
        raise ValueError("[Leaderboard] submission_id and either run_id or policy are required.")

    same_notebook = [row for row in rows if row["submission_id"].strip() == submission_id]
    matches = [row for row in same_notebook if policy and row["policy"].strip() == policy]
    if not matches and run_id:
        matches = [
            row for row in same_notebook
            if row["run_id"].strip() == run_id and (not policy or not row["policy"].strip())
        ]
    if not matches and not policy:
        matches = [row for row in same_notebook if not row["policy"].strip()]
    if len(matches) > 1:
        raise ValueError(f"[Leaderboard] Ambiguous rows for submission_id '{submission_id}'.")
    if matches:
        existing = matches[0]
        metadata_columns = ("policy", "run_id", "execution_status")
        proposed = {
            **normalized,
            **{column: normalized[column] or existing[column] for column in metadata_columns},
        }
        if any(
            existing[column] != proposed[column]
            for column in LEADERBOARD_COLUMNS
            if column not in metadata_columns or existing[column]
        ):
            raise ValueError(
                f"[Leaderboard] Conflicting rows for submission_id '{submission_id}'. "
                f"Existing={existing}, proposed={proposed}"
            )
        rows[rows.index(existing)] = proposed
    else:
        rows.append(normalized)

    rows.sort(key=lambda row: row["submission_id"])

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            temporary_path = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=LEADERBOARD_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safely update one Kaggle leaderboard row.")
    parser.add_argument("--csv", default="artifacts/results/leaderboard_submissions.csv")
    parser.add_argument("--submission-id", required=True)
    parser.add_argument("--run-id", default="")
    parser.add_argument("--policy", default="", help="Policy name shown in the report.")
    parser.add_argument("--proxy-score-6", default="")
    parser.add_argument("--val-score-30", default="")
    parser.add_argument("--public-lb-score", default="")
    parser.add_argument("--execution-status", default="")
    args = parser.parse_args(argv)

    upsert_leaderboard(
        args.csv,
        {
            "submission_id": args.submission_id,
            "policy": args.policy,
            "run_id": args.run_id,
            "proxy_score_6": args.proxy_score_6,
            "val_score_30": args.val_score_30,
            "public_lb_score": args.public_lb_score,
            "execution_status": args.execution_status,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
