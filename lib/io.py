"""Đọc/ghi gói dữ liệu và JSON kết quả cho lab t4d27."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

SLICE_NAMES = ("day_clear", "day_occluded", "night_clear", "night_rain")
SLICE_TO_ID = {name: idx for idx, name in enumerate(SLICE_NAMES)}


@dataclass
class DataPack:
    path: Path
    meta: dict
    real: dict[str, np.ndarray]
    gen: dict[str, np.ndarray]
    sim: dict[str, np.ndarray]


def _npz_dict(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def load_pack(path: Path) -> DataPack:
    path = Path(path)
    meta_path = path / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"Chưa có dữ liệu tại {path}: chạy python run.py gen-data")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return DataPack(
        path=path,
        meta=meta,
        real=_npz_dict(path / "real_pool.npz"),
        gen=_npz_dict(path / "gen_pool.npz"),
        sim=_npz_dict(path / "sim_pool.npz"),
    )


def check_hashes(path: Path) -> list[str]:
    """Trả danh sách tệp bị thiếu hoặc sai SHA-256 so với meta.json."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    bad = []
    for rel, digest in meta.get("files_sha256", {}).items():
        p = path / rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            bad.append(rel)
    return bad


def _clean_json(obj):
    if isinstance(obj, np.ndarray):
        return [_clean_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return round(v, 6) if np.isfinite(v) else None
    if isinstance(obj, (np.integer, int)) and not isinstance(obj, bool):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean_json(v) for v in obj]
    return obj


def write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean_json(data), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
