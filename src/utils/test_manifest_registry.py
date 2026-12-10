import csv
import json

import pytest

from src.utils.manifest import rebuild_run_registry


def _manifest(run_id, owner, task, round_number=0, status="completed"):
    return {
        "run_id": run_id,
        "timestamp_utc": "2026-12-04T14:00:00+00:00",
        "owner": owner,
        "task": task,
        "round": round_number,
        "stage": "dagger" if "dagger" in task else "benchmark",
        "arch": "attention",
        "status": status,
        "split": "proxy_6",
        "metrics": {
            "mean_score": 1.25,
            "median_score": 1.1,
            "worst_score": 1.8,
        },
        "compute": {
            "estimated_gpu_hours": 2.5,
        },
    }


def test_rebuild_registry_writes_fixed_columns_and_sort(tmp_path):
    manifests_dir = tmp_path / "manifests"
    archived_dagger_dir = manifests_dir / "old_dagger"
    archived_dagger_dir.mkdir(parents=True)

    (archived_dagger_dir / "z.json").write_text(
        json.dumps(_manifest("tv1_attn_dagger01", "TV1", "dagger_r1", 1)),
        encoding="utf-8",
    )
    (manifests_dir / "a.json").write_text(
        json.dumps(_manifest("tv2_teacher_v1", "TV2", "benchmark_proxy6")),
        encoding="utf-8",
    )

    registry_path = tmp_path / "run_registry.csv"
    rebuild_run_registry(manifests_dir, registry_path)

    with registry_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert reader.fieldnames == [
        "run_id",
        "round",
        "owner",
        "stage",
        "arch",
        "split",
        "mean_score",
        "median_score",
        "worst_score",
        "estimated_gpu_hours",
        "manifest_path",
        "updated_at",
    ]
    assert [row["run_id"] for row in rows] == [
        "tv1_attn_dagger01",
        "tv2_teacher_v1",
    ]
    assert rows[0]["round"] == "1"
    assert rows[0]["mean_score"] == "1.25"
    assert rows[0]["estimated_gpu_hours"] == "2.5"
    assert "/old_dagger/z.json" in rows[0]["manifest_path"]


def test_rebuild_registry_leaves_scores_blank_when_unscored(tmp_path):
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    payload = _manifest("tv1_attn_bc01", "TV1", "train_distill")
    payload["metrics"] = {}
    (manifests_dir / "run.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    registry_path = tmp_path / "run_registry.csv"
    rebuild_run_registry(manifests_dir, registry_path)

    with registry_path.open("r", encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f))
    assert row["mean_score"] == ""
    assert row["median_score"] == ""
    assert row["worst_score"] == ""


def test_rebuild_registry_skips_data_audit_json(tmp_path):
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    (manifests_dir / "data_audit_synth_1b_smoke_v1.json").write_text(
        json.dumps({
            "run_id": "synth_1b_smoke_v1",
            "audit_overlap_count": 0,
            "num_buildings": 1,
        }),
        encoding="utf-8",
    )
    (manifests_dir / "synth_1b_smoke_v1.json").write_text(
        json.dumps(_manifest(
            "synth_1b_smoke_v1",
            "TV2",
            "generate_synthetic_train_envs",
        )),
        encoding="utf-8",
    )

    rebuild_run_registry(manifests_dir, tmp_path / "run_registry.csv")

    with (tmp_path / "run_registry.csv").open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [row["run_id"] for row in rows] == ["synth_1b_smoke_v1"]


def test_rebuild_registry_rejects_duplicate_different_content(tmp_path):
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    first = _manifest("tv1_attn_bc01", "TV1", "train_distill")
    second = dict(first)
    second["status"] = "selected"

    (manifests_dir / "first.json").write_text(json.dumps(first), encoding="utf-8")
    (manifests_dir / "second.json").write_text(json.dumps(second), encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate key"):
        rebuild_run_registry(
            manifests_dir,
            tmp_path / "run_registry.csv",
        )
