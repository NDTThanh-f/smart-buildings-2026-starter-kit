"""Safely upsert Kaggle submission rows into leaderboard_submissions.csv."""

from __future__ import annotations

import argparse
import csv
import os
import tempfile
from pathlib import Path
from typing import Any


LEADERBOARD_COLUMNS = (
    "submission_id",
    "run_id",
    "proxy_score_6",
    "val_score_30",
    "public_lb_score",
)


def upsert_leaderboard(
    csv_path: str | Path,
    submission: dict[str, Any],
) -> list[dict[str, str]]:
    """Upsert by submission_id without duplicates or conflicting silent overwrites."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    if path.exists():
        if path.stat().st_size:
            with path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != list(LEADERBOARD_COLUMNS):
                    raise ValueError(
                        f"[Leaderboard] Invalid header in '{path}'. "
                        f"Expected {list(LEADERBOARD_COLUMNS)}."
                    )
                rows = [dict(row) for row in reader]

    normalized = {
        column: "" if submission.get(column) is None else str(submission.get(column, ""))
        for column in LEADERBOARD_COLUMNS
    }
    submission_id = normalized["submission_id"].strip()
    run_id = normalized["run_id"].strip()
    if not submission_id or not run_id:
        raise ValueError("[Leaderboard] submission_id and run_id are required.")

    matches = [row for row in rows if row["submission_id"].strip() == submission_id]
    if matches:
        existing = matches[0]
        if any(existing[column] != normalized[column] for column in LEADERBOARD_COLUMNS):
            raise ValueError(
                f"[Leaderboard] Conflicting rows for submission_id '{submission_id}'. "
                f"Existing={existing}, proposed={normalized}"
            )
        deduplicated = [row for row in rows if row["submission_id"].strip() != submission_id]
        deduplicated.append(normalized)
    else:
        deduplicated = [*rows, normalized]

    deduplicated.sort(key=lambda row: row["submission_id"])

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
            writer.writerows(deduplicated)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return deduplicated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Safely update one Kaggle leaderboard row.")
    parser.add_argument("--csv", default="artifacts/results/leaderboard_submissions.csv")
    parser.add_argument("--submission-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--proxy-score-6", default="")
    parser.add_argument("--val-score-30", default="")
    parser.add_argument("--public-lb-score", default="")
    args = parser.parse_args(argv)

    upsert_leaderboard(
        args.csv,
        {
            "submission_id": args.submission_id,
            "run_id": args.run_id,
            "proxy_score_6": args.proxy_score_6,
            "val_score_30": args.val_score_30,
            "public_lb_score": args.public_lb_score,
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())