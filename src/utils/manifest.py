"""
src/utils/manifest.py
Nguồn kiểm chứng chính thức (Single Source of Truth) cho tính tái lập,
kiểm toán chống rò rỉ dữ liệu, đo lường GPU thực tế và xác minh submission.
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

# 6 tòa nhà Validation khóa cứng theo smart_buildings/training_set.yaml
VAL_BUILDING_IDS = frozenset({
    "building_train_1",
    "building_train_2",
    "building_train_4",
    "building_train_5",
    "building_train_7",
    "building_train_8",
})

VALID_SPLITS = frozenset({"train", "val", "test", "smoke_test"})
VALID_QUOTA_CYCLES = frozenset({"cycle_1_d1_d5", "cycle_2_d6_d10"})

REQUIRED_COMPUTE_FIELDS = frozenset({
    "quota_cycle",
    "accelerator",
    "gpu_name",
    "active_gpu_count",
    "max_cuda_mem_mb",
    "wall_time_minutes",
    "estimated_gpu_hours",
})

REQUIRED_MANIFEST_FIELDS = frozenset({
    "run_id",
    "timestamp_utc",
    "owner",
    "task",
    "git_commit_hash",
    "seed",
    "split",
    "audit_overlap_count",
    "building_ids",
    "total_episodes",
    "total_steps",
    "teacher_version",
    "model_version",
    "compute",
})


class RunTimer:
    """Bộ đếm thời gian chạy chuẩn xác cho từng phiên."""

    def __init__(self) -> None:
        self.start_time = time.perf_counter()

    def elapsed_minutes(self) -> float:
        return round((time.perf_counter() - self.start_time) / 60.0, 3)


def _sanitize_for_json(obj: Any, path: str = "root") -> Any:
    """
    Chuyển đổi đệ quy NumPy, Path, set sang kiểu Python chuẩn và từ chối
    mọi giá trị NaN/Infinity để đảm bảo đầu ra tuân thủ chuẩn JSON nghiêm ngặt.
    """
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v, f"{path}.{k}") for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(v, f"{path}[{i}]") for i, v in enumerate(obj)]
    if isinstance(obj, (set, frozenset)):
        return [_sanitize_for_json(v, f"{path}{{}}") for v in sorted(obj, key=str)]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_for_json(obj.tolist(), path)
    if isinstance(obj, np.generic):
        return _sanitize_for_json(obj.item(), path)
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(
            f"[Manifest Error] Giá trị số thực không hữu hạn ({obj}) tại '{path}'. "
            "Không cho phép ghi NaN/Infinity vào manifest."
        )
    return obj


def _required_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"[Manifest Error] '{field}' phải là chuỗi không rỗng.")
    return value.strip()


def _required_seed(value: Any) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError("[Manifest Error] 'seed' phải là số nguyên không âm.")
    seed = int(value)
    if seed < 0:
        raise ValueError("[Manifest Error] 'seed' phải là số nguyên không âm.")
    return seed


def _nonnegative_count(value: Any, field: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"[Manifest Error] '{field}' phải là số nguyên không âm.")
    count = int(value)
    if count < 0:
        raise ValueError(f"[Manifest Error] '{field}' phải là số nguyên không âm.")
    return count


def get_git_commit_hash() -> str:
    """Lấy commit hiện tại hoặc dùng GIT_COMMIT_HASH khi chạy ngoài Git checkout."""
    env_hash = os.environ.get("GIT_COMMIT_HASH", "").strip()
    commit = ""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as exc:
        if env_hash:
            return env_hash
        if isinstance(exc, subprocess.TimeoutExpired) and commit:
            return f"{commit}-dirty-status-unknown"
        raise RuntimeError(
            "Không lấy được Git commit hash; hãy chạy trong Git checkout "
            "hoặc đặt GIT_COMMIT_HASH."
        ) from exc

    if not commit:
        if env_hash:
            return env_hash
        raise RuntimeError("Git trả về commit hash rỗng.")
    return f"{commit}-dirty" if dirty else commit


def validate_split_and_leakage(
    split: str, building_ids: list[str] | set[str]
) -> tuple[str, int]:
    """
    Xác thực tên split hợp lệ và kiểm toán rò rỉ dữ liệu giữa Train/Test và Validation:
    - "train" và "test": CẤM TUYỆT ĐỐI chứa bất kỳ tòa nhà nào trong VAL_BUILDING_IDS (overlap phải bằng 0).
    - "val": Dùng cho đánh giá chuẩn 8.640 bước trên VAL_BUILDING_IDS.
    - "smoke_test": Chạy kiểm tra nhanh (ví dụ 288 bước trên building_train_1); được phép dùng
      VAL_BUILDING_IDS nhưng không bao giờ được nạp làm dữ liệu huấn luyện.
    """
    norm_split = str(split).strip().lower()
    if norm_split not in VALID_SPLITS:
        raise ValueError(
            f"[Manifest Error] split='{split}' không hợp lệ. "
            f"Chỉ chấp nhận một trong: {sorted(VALID_SPLITS)}"
        )

    if not isinstance(building_ids, (list, set, frozenset)):
        raise ValueError("[Manifest Error] building_ids phải là list hoặc set.")
    if any(not isinstance(building_id, str) or not building_id.strip() for building_id in building_ids):
        raise ValueError("[Manifest Error] building_ids chỉ được chứa chuỗi không rỗng.")
    b_set = set(building_ids)
    if norm_split in {"train", "val", "test"} and len(b_set) == 0:
        raise ValueError(
            f"[Manifest Error] split='{norm_split}' yêu cầu danh sách building_ids không rỗng."
        )

    overlap = b_set.intersection(VAL_BUILDING_IDS)
    overlap_count = len(overlap)

    if norm_split == "val" and not b_set.issubset(VAL_BUILDING_IDS):
        unexpected = sorted(b_set - VAL_BUILDING_IDS)
        raise ValueError(
            f"[Manifest Error] split='val' chỉ được chứa validation building IDs; "
            f"không hợp lệ: {unexpected}"
        )

    if norm_split in {"train", "test"} and overlap_count > 0:
        raise ValueError(
            f"[DATA LEAKAGE ERROR] split='{norm_split}' chứa {overlap_count} tòa nhà "
            f"thuộc tập validation: {sorted(overlap)}"
        )

    return norm_split, overlap_count


def _validate_compute_dict(compute_info: Any) -> dict[str, Any]:
    """Xác thực cấu trúc của khối compute trước khi lưu hoặc in báo cáo."""
    if not isinstance(compute_info, dict):
        raise ValueError("[Manifest Error] stats['compute'] phải là một dict.")

    missing = sorted(REQUIRED_COMPUTE_FIELDS - set(compute_info.keys()))
    if missing:
        raise ValueError(
            f"[Manifest Error] stats['compute'] thiếu các trường bắt buộc: {missing}"
        )

    if compute_info["quota_cycle"] not in VALID_QUOTA_CYCLES:
        raise ValueError(
            f"[Manifest Error] compute['quota_cycle']='{compute_info['quota_cycle']}' không hợp lệ."
        )

    wall_min = float(compute_info["wall_time_minutes"])
    gpu_hrs = float(compute_info["estimated_gpu_hours"])
    max_cuda_mem_mb = float(compute_info["max_cuda_mem_mb"])
    active_gpu_count = compute_info["active_gpu_count"]
    accelerator = compute_info["accelerator"]
    gpu_name = compute_info["gpu_name"]

    if not math.isfinite(wall_min) or wall_min < 0.0:
        raise ValueError(f"[Manifest Error] wall_time_minutes không hợp lệ: {wall_min}")
    if not math.isfinite(gpu_hrs) or gpu_hrs < 0.0:
        raise ValueError(f"[Manifest Error] estimated_gpu_hours không hợp lệ: {gpu_hrs}")
    if not math.isfinite(max_cuda_mem_mb) or max_cuda_mem_mb < 0.0:
        raise ValueError(f"[Manifest Error] max_cuda_mem_mb không hợp lệ: {max_cuda_mem_mb}")
    if (
        isinstance(active_gpu_count, (bool, np.bool_))
        or not isinstance(active_gpu_count, (int, np.integer))
        or active_gpu_count < 0
    ):
        raise ValueError(
            f"[Manifest Error] active_gpu_count không hợp lệ: {active_gpu_count}"
        )
    if not isinstance(accelerator, str) or not isinstance(gpu_name, str):
        raise ValueError("[Manifest Error] accelerator và gpu_name phải là chuỗi.")

    expected_gpu_hours = round(wall_min * int(active_gpu_count) / 60.0, 4)
    if not math.isclose(gpu_hrs, expected_gpu_hours, rel_tol=0.0, abs_tol=0.00005):
        raise ValueError(
            "[Manifest Error] estimated_gpu_hours không khớp wall_time_minutes "
            "và active_gpu_count."
        )
    if active_gpu_count == 0:
        if accelerator != "CPU" or gpu_hrs != 0.0:
            raise ValueError(
                "[Manifest Error] CPU compute phải có accelerator='CPU' "
                "và estimated_gpu_hours=0."
            )
    elif not accelerator.startswith("GPU (") or not gpu_name.strip():
        raise ValueError(
            "[Manifest Error] GPU compute cần accelerator dạng 'GPU (...)' "
            "và gpu_name không rỗng."
        )

    return compute_info


def get_compute_stats(
    wall_time_minutes: float,
    quota_cycle: str,
    device: str | None = None,
    active_gpu_count: int | None = None,
) -> dict[str, Any]:
    """
    Đo lường tài nguyên thực tế sử dụng:
    - Yêu cầu truyền tường minh wall_time_minutes và quota_cycle (không dùng giá trị ngầm định).
    - Nếu device == 'cuda': bắt buộc PyTorch và CUDA phải khả dụng, nếu không ném RuntimeError.
    - Nếu device == 'cpu': ghi nhận 0.0 giờ GPU kể cả khi máy có gắn GPU.
    """
    if quota_cycle not in VALID_QUOTA_CYCLES:
        raise ValueError(
            f"[Manifest Error] quota_cycle='{quota_cycle}' không hợp lệ. "
            f"Chỉ chấp nhận: {sorted(VALID_QUOTA_CYCLES)}"
        )

    wall_min = float(wall_time_minutes)
    if not math.isfinite(wall_min) or wall_min < 0.0:
        raise ValueError(f"[Manifest Error] wall_time_minutes không hợp lệ: {wall_time_minutes}")

    accelerator = "CPU"
    gpu_name = "None"
    used_gpus = 0
    max_cuda_mem_mb = 0.0

    if device is not None and not isinstance(device, str):
        raise ValueError("[Manifest Error] device phải là chuỗi 'cpu', 'cuda' hoặc None.")
    norm_device = device.strip().lower() if device is not None else None
    if norm_device not in {None, "cpu", "cuda"}:
        raise ValueError(f"[Manifest Error] device='{device}' phải là 'cpu', 'cuda' hoặc None.")
    if active_gpu_count is not None and (
        isinstance(active_gpu_count, (bool, np.bool_))
        or not isinstance(active_gpu_count, (int, np.integer))
        or active_gpu_count < 0
    ):
        raise ValueError(f"[Manifest Error] active_gpu_count không hợp lệ: {active_gpu_count}")
    if norm_device == "cpu" and active_gpu_count not in (None, 0):
        raise ValueError("[Manifest Error] device='cpu' không thể có active_gpu_count > 0.")

    if norm_device != "cpu":
        try:
            import torch
        except ImportError as exc:
            if norm_device == "cuda":
                raise RuntimeError(
                    "[Manifest Error] Yêu cầu device='cuda' nhưng không import được torch."
                ) from exc
            torch = None  # type: ignore[assignment]

        if torch is not None:
            cuda_ok = torch.cuda.is_available()
            if norm_device == "cuda" and not cuda_ok:
                raise RuntimeError(
                    "[Manifest Error] Yêu cầu device='cuda' nhưng torch.cuda.is_available() == False."
                )

            if cuda_ok:
                max_cuda_mem_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 2)
                if norm_device == "cuda" or max_cuda_mem_mb > 0.0:
                    hw_gpus = torch.cuda.device_count()
                    used_gpus = int(active_gpu_count) if active_gpu_count is not None else 1
                    if used_gpus < 1 or used_gpus > hw_gpus:
                        raise ValueError(
                            f"[Manifest Error] active_gpu_count={used_gpus} vượt quá số GPU hiện có ({hw_gpus})."
                        )
                    gpu_name = torch.cuda.get_device_name(0)
                    accelerator = f"GPU ({gpu_name} x{used_gpus})"

    if norm_device is None and active_gpu_count not in (None, 0) and used_gpus == 0:
        raise RuntimeError(
            "active_gpu_count được chỉ định nhưng không phát hiện CUDA activity; "
            "nếu run thực sự dùng GPU, truyền device='cuda'."
        )

    wall_hours = wall_min / 60.0
    estimated_gpu_hours = round(wall_hours * used_gpus, 4) if used_gpus > 0 else 0.0

    return {
        "quota_cycle": quota_cycle,
        "accelerator": accelerator,
        "gpu_name": gpu_name,
        "active_gpu_count": used_gpus,
        "max_cuda_mem_mb": max_cuda_mem_mb,
        "wall_time_minutes": round(wall_min, 3),
        "estimated_gpu_hours": estimated_gpu_hours,
    }


def save_manifest(
    run_id: str,
    config: dict[str, Any],
    stats: dict[str, Any],
    out_dir: str | Path = "artifacts/manifests",
    overwrite: bool = False,
) -> Path:
    """
    Ghi file manifest JSON chuẩn hóa.
    - Ném FileExistsError nếu run_id đã tồn tại và overwrite=False.
    - Bắt buộc phải có quota_cycle và wall_time_minutes (nếu không truyền sẵn stats['compute']).
    """
    run_id = str(run_id).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id) or run_id.endswith("."):
        raise ValueError(
            "[Manifest Error] run_id chỉ được chứa chữ, số, dấu '.', '_' hoặc '-', "
            "bắt đầu bằng chữ/số và tối đa 128 ký tự."
        )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / f"{run_id}.json"

    if file_path.exists() and not overwrite:
        raise FileExistsError(
            f"[Manifest Error] File manifest đã tồn tại tại '{file_path}'. "
            "Hãy đổi run_id mới hoặc truyền overwrite=True nếu cố ý ghi đè."
        )

    raw_split = str(config.get("split", stats.get("split", "")))
    building_ids = [str(b) for b in stats.get("building_ids", config.get("building_ids", []))]
    scenario_ids = [str(s) for s in stats.get("scenario_ids", config.get("scenario_ids", []))]

    norm_split, overlap_count = validate_split_and_leakage(raw_split, building_ids)

    if "compute" in stats and stats["compute"] is not None:
        compute_info = _validate_compute_dict(stats["compute"])
        configured_cycle = config.get("quota_cycle", stats.get("quota_cycle"))
        if configured_cycle is not None and compute_info["quota_cycle"] != configured_cycle:
            raise ValueError(
                "[Manifest Error] quota_cycle trong config/stats không khớp stats['compute']."
            )
    else:
        if "wall_time_minutes" not in stats or stats["wall_time_minutes"] is None:
            raise ValueError(
                "[Manifest Error] Thiếu 'wall_time_minutes' trong stats (hãy dùng RunTimer.elapsed_minutes())."
            )
        quota_cycle = config.get("quota_cycle", stats.get("quota_cycle"))
        if quota_cycle is None:
            raise ValueError(
                "[Manifest Error] Thiếu 'quota_cycle' trong config/stats "
                f"(bắt buộc chọn một trong: {sorted(VALID_QUOTA_CYCLES)})."
            )
        device = config.get("device", stats.get("device", None))
        active_gpu_count = config.get("active_gpu_count", stats.get("active_gpu_count", None))
        compute_info = get_compute_stats(
            wall_time_minutes=float(stats["wall_time_minutes"]),
            quota_cycle=str(quota_cycle),
            device=device,
            active_gpu_count=active_gpu_count,
        )

    owner = _required_text(config.get("owner"), "owner")
    task = _required_text(config.get("task"), "task")
    seed = _required_seed(config.get("seed"))
    commit_hash = _required_text(get_git_commit_hash(), "git_commit_hash")
    if commit_hash.lower() in {"unknown", "unknown-offline"}:
        raise ValueError(
            "[Manifest Error] Cần commit hash thật; đặt GIT_COMMIT_HASH "
            "khi tạo manifest ngoài Git checkout."
        )

    manifest_data: dict[str, Any] = {
        "run_id": str(run_id),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "owner": owner,
        "task": task,
        "git_commit_hash": commit_hash,
        "seed": seed,
        "split": norm_split,
        "audit_overlap_count": overlap_count,
        "building_ids": building_ids,
        "scenario_ids": scenario_ids,
        "total_episodes": _nonnegative_count(
            stats.get("total_episodes", len(scenario_ids)), "total_episodes"
        ),
        "total_steps": _nonnegative_count(stats.get("total_steps", 0), "total_steps"),
        "feature_schema_version": str(config.get("feature_schema_version", "v1_kelvin_zscore_map")),
        "teacher_version": str(config.get("teacher_version", "none")),
        "model_version": str(config.get("model_version", "none")),
        "resume_from": config.get("resume_from", None),
        "compute": compute_info,
        "metrics": stats.get("metrics", {}),
        "config": config,
    }

    safe_payload = _sanitize_for_json(manifest_data)
    payload_text = json.dumps(
        safe_payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path,
            prefix=f".{run_id}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            temporary_path = Path(f.name)
            f.write(payload_text)
            f.flush()
            os.fsync(f.fileno())

        if overwrite:
            os.replace(temporary_path, file_path)
        else:
            try:
                os.link(temporary_path, file_path)
            except FileExistsError as exc:
                raise FileExistsError(
                    f"[Manifest Error] File manifest đã tồn tại tại '{file_path}'. "
                    "Hãy đổi run_id mới hoặc truyền overwrite=True nếu cố ý ghi đè."
                ) from exc
    finally:
        if temporary_path is not None:
            try:
                temporary_path.unlink()
            except FileNotFoundError:
                pass

    print(
        f"[Manifest] Saved {file_path} | commit={safe_payload['git_commit_hash']} | "
        f"split={norm_split} | compute={compute_info['accelerator']} ({compute_info['estimated_gpu_hours']}h GPU)"
    )
    return file_path


def load_and_verify_manifest(
    manifest_path: str | Path,
    strict: bool = True,
) -> dict[str, Any]:
    """
    Nạp và kiểm tra tính toàn vẹn của manifest trước khi chạy Offline Submission.
    Khi strict=True (mặc định), ném exception nếu thiếu file, thiếu trường bắt buộc
    hoặc phát hiện data leakage.
    """
    p = Path(manifest_path)
    if not p.exists():
        msg = f"[Manifest Verification Failed] Không tìm thấy file manifest tại: {p}"
        if strict:
            raise FileNotFoundError(msg)
        print(f"WARNING: {msg}")
        return {}

    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"[Manifest Verification Failed] Nội dung '{p}' không phải JSON object.")

    missing = sorted(REQUIRED_MANIFEST_FIELDS - set(data.keys()))
    if missing:
        raise ValueError(
            f"[Manifest Verification Failed] File '{p}' thiếu các trường bắt buộc: {missing}"
        )

    if not str(data["run_id"]).strip():
        raise ValueError(f"[Manifest Verification Failed] 'run_id' rỗng trong '{p}'.")

    _required_text(data["owner"], "owner")
    _required_text(data["task"], "task")
    commit_hash = _required_text(data["git_commit_hash"], "git_commit_hash")
    if commit_hash.lower() in {"unknown", "unknown-offline"}:
        raise ValueError(
            f"[Manifest Verification Failed] Commit hash không hợp lệ trong '{p}'."
        )
    _required_seed(data["seed"])
    _nonnegative_count(data["total_steps"], "total_steps")
    _nonnegative_count(data["total_episodes"], "total_episodes")
    _validate_compute_dict(data["compute"])
    _, overlap_count = validate_split_and_leakage(data["split"], data["building_ids"])
    stored_overlap_count = data["audit_overlap_count"]
    if (
        isinstance(stored_overlap_count, bool)
        or not isinstance(stored_overlap_count, int)
        or stored_overlap_count != overlap_count
    ):
        raise ValueError(
            f"[Manifest Verification Failed] audit_overlap_count={stored_overlap_count} "
            f"không khớp giá trị tính lại ({overlap_count}) trong '{p}'."
        )

    print(
        f"[Manifest Verified] run_id={data['run_id']} | "
        f"commit={data['git_commit_hash']} | "
        f"split={data['split']} | "
        f"teacher={data['teacher_version']} | "
        f"model={data['model_version']}"
    )
    return data