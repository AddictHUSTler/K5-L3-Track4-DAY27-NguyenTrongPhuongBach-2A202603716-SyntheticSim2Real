"""Bộ sinh dữ liệu cá nhân hoá theo MSHV cho lab t4d27 (FROZEN — học viên không sửa).

Mỗi MSHV sinh một gói dữ liệu gồm 3 tệp nén NumPy trong `data/my_data/`:
  - real_pool.npz : dữ liệu thật có `scene_id`, `slice_id`, nhãn, và 120 khung đêm mưa chưa gán nhãn
  - gen_pool.npz  : dữ liệu AI sinh có điều kiện (kèm prompt_boxes, verifier_boxes, lỗi nhãn ẩn, trùng lặp, rò rỉ)
  - sim_pool.npz  : dữ liệu render từ 3D simulator (nhãn sạch nhưng lệch thang đo kênh, lệch tâm và thiếu rớt cảm biến)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

GENERATOR_VERSION = "t4d27-v1.0"
DIM = 32


def seed_from_mshv(mshv: str) -> int:
    digest = hashlib.sha256(f"{GENERATOR_VERSION}:{mshv.strip()}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def variant_from_seed(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    return {
        "dropout_p": round(float(rng.uniform(0.16, 0.28)), 3),
        "rain_shift": round(float(rng.uniform(0.55, 0.95)), 3),
        "sim_exaggerate": round(float(rng.uniform(3.2, 4.4)), 3),
        "sim_offset": round(float(rng.uniform(1.15, 1.65)), 3),
        "halluc_rate": round(float(rng.uniform(0.28, 0.36)), 3),
        "dup_rate": round(float(rng.uniform(0.18, 0.25)), 3),
        "leak_count": int(rng.integers(18, 28)),
    }


W_DAY = np.array([0.95, -0.90, 0.85, -0.80, 0.78, -0.75, 0.72, -0.70, 0.65, -0.62])  # kênh 0..9
W_OCC = np.array([0.85, -0.80, 0.75, -0.70, 0.68, -0.65])                              # kênh 10..15
W_RAIN = np.array([1.15, -1.10, 1.05, -1.00, 0.95, -0.90])                             # kênh 16..21
# kênh 22..31 (10 chiều): đặc trưng bối cảnh tĩnh của từng đoạn video (gây rò rỉ nặng nếu chia theo khung!)


def _apply_dropout(X: np.ndarray, p: float, rng: np.random.Generator) -> np.ndarray:
    if p <= 0.0:
        return X.copy()
    mask = rng.random(X.shape) < p
    out = X.copy()
    out[mask] = 0.0
    return out


def _sample_real_scenes(
    rng: np.random.Generator,
    n_scenes: int,
    frames_per_scene: int,
    slice_id: int,
    variant: dict,
    scene_offset: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    embs, labels, slices, scenes = [], [], [], []
    rain_shift = variant["rain_shift"]
    drop_p = variant["dropout_p"]

    for s_idx in range(n_scenes):
        sid = scene_offset + s_idx
        y_scene = int(s_idx % 2 == 0)
        sgn = 1.0 if y_scene == 1 else -1.0
        scene_bg = rng.normal(0.0, 1.35, size=10)

        for _ in range(frames_per_scene):
            x = rng.normal(0.0, 0.52, size=DIM)
            x[22:32] = scene_bg + rng.normal(0.0, 0.12, size=10)
            if slice_id == 0:  # day_clear (nhóm bảo vệ)
                x[0:10] += sgn * 0.44 * W_DAY
                x[10:16] += sgn * 0.14 * W_OCC
            elif slice_id == 1:  # day_occluded
                x[0:10] += sgn * 0.25 * W_DAY
                x[10:16] += sgn * 0.65 * W_OCC
            elif slice_id == 2:  # night_clear
                x[0:10] += sgn * 0.14 * W_DAY
                x[10:16] += sgn * 0.62 * W_OCC
            else:  # slice_id == 3: night_rain (mục tiêu ca hiếm)
                x[0:10] += -0.10 * W_DAY * rain_shift
                x[10:16] += sgn * 0.06 * W_OCC
                x[16:22] += sgn * 0.82 * W_RAIN
                x = _apply_dropout(x[None, :], drop_p, rng)[0]

            embs.append(x)
            labels.append(y_scene)
            slices.append(slice_id)
            scenes.append(sid)

    return (
        np.asarray(embs, dtype=np.float32),
        np.asarray(labels, dtype=np.int64),
        np.asarray(slices, dtype=np.int64),
        np.asarray(scenes, dtype=np.int64),
    )


def _make_clean_night_rain(n: int, y: np.ndarray, variant: dict, rng: np.random.Generator) -> np.ndarray:
    rain_shift = variant["rain_shift"]
    drop_p = variant["dropout_p"]
    sgn = np.where(y == 1, 1.0, -1.0)[:, None]

    X = rng.normal(0.0, 0.55, size=(n, DIM))
    X[:, 22:32] = rng.normal(0.0, 0.75, size=(n, 10))
    X[:, 0:10] += -0.05 * W_DAY * rain_shift
    X[:, 10:16] += sgn * 0.06 * W_OCC
    # Kênh ban ngày trong mẫu tổng hợp đêm mưa có nhiễu mưa nhẹ để nếu đẩy alpha quá cao (>=0.75) sẽ làm tụt F1 ban ngày > 2%
    X[:, 0:7] += -sgn * 0.07 * W_DAY[:7]
    X[:, 16:22] += sgn * 0.72 * W_RAIN
    X = _apply_dropout(X, drop_p, rng)
    return X.astype(np.float32)


def generate(out_dir: Path, variant: dict, seed: int, mshv: str = "HIDDEN") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # 1. Dữ liệu thật theo từng cảnh (6 khung / cảnh)
    parts_X, parts_y, parts_sl, parts_sc, parts_is_val = [], [], [], [], []
    scene_cursor = 100
    spec = [
        (0, 84, 60),   # day_clear: 504 train, 360 val (180 dương -> bước 0,55%)
        (1, 16, 12),   # day_occluded: 96 train, 72 val
        (2, 12, 10),   # night_clear: 72 train, 60 val
        (3, 2, 20),    # night_rain: chỉ 2 cảnh train (12 khung — cực hiếm!), 20 cảnh val (120 khung, 60 dương)
    ]
    for sl_id, n_tr, n_va in spec:
        X_s, y_s, sl_s, sc_s = _sample_real_scenes(rng, n_tr + n_va, 6, sl_id, variant, scene_cursor)
        val_scene_set = set(range(scene_cursor + n_tr, scene_cursor + n_tr + n_va))
        is_val_s = np.array([1 if sc in val_scene_set else 0 for sc in sc_s], dtype=np.int64)
        scene_cursor += n_tr + n_va
        parts_X.append(X_s)
        parts_y.append(y_s)
        parts_sl.append(sl_s)
        parts_sc.append(sc_s)
        parts_is_val.append(is_val_s)

    X_all = np.concatenate(parts_X, axis=0)
    y_all = np.concatenate(parts_y, axis=0)
    sl_all = np.concatenate(parts_sl, axis=0)
    sc_all = np.concatenate(parts_sc, axis=0)
    honest_val_mask = np.concatenate(parts_is_val, axis=0).astype(bool)

    # Chia sai theo khung (leaky frame split): chọn 2 khung/cảnh đưa vào val -> mọi cảnh đều nằm ở cả train lẫn val!
    leaky_val_mask = np.zeros(len(y_all), dtype=bool)
    for sc in np.unique(sc_all):
        idx = np.where(sc_all == sc)[0]
        chosen = rng.choice(idx, size=2, replace=False)
        leaky_val_mask[chosen] = True

    # 140 khung đêm mưa thật chưa gán nhãn để ước lượng khoảng cách Sim-to-Real ở CP4
    y_unlab_hidden = np.tile([0, 1], 70)
    rng.shuffle(y_unlab_hidden)
    real_unlabeled_nr = _make_clean_night_rain(140, y_unlab_hidden, variant, rng)

    # 2. Sinh gen_pool (640 mẫu AI sinh)
    n_gen = 640
    gen_y = rng.integers(0, 2, size=n_gen, dtype=np.int64)
    gen_X = _make_clean_night_rain(n_gen, gen_y, variant, rng)

    p_xy = rng.uniform(40.0, 380.0, size=(n_gen, 2))
    p_wh = rng.uniform(50.0, 140.0, size=(n_gen, 2))
    prompt_boxes = np.column_stack([p_xy, p_xy + p_wh]).astype(np.float32)
    jitter = rng.normal(0.0, 3.5, size=(n_gen, 4)).astype(np.float32)
    verifier_boxes = (prompt_boxes + jitter).astype(np.float32)
    verifier_scores = rng.uniform(0.72, 0.98, size=n_gen).astype(np.float32)
    ghost_count = np.zeros(n_gen, dtype=np.int64)
    is_clean_gt = np.ones(n_gen, dtype=np.int64)

    n_bad = int(round(n_gen * variant["halluc_rate"]))
    bad_idx = rng.choice(n_gen, size=n_bad, replace=False)
    n_miss = n_bad // 3
    n_shift = n_bad // 3
    miss_idx = bad_idx[:n_miss]
    shift_idx = bad_idx[n_miss : n_miss + n_shift]
    ghost_idx = bad_idx[n_miss + n_shift :]

    # (a) Missing object: nhãn đòi y=1 nhưng ảnh không có người -> đặc trưng âm mạnh!
    gen_y[miss_idx] = 1
    gen_X[miss_idx] = _make_clean_night_rain(len(miss_idx), np.zeros(len(miss_idx), dtype=int), variant, rng)
    gen_X[miss_idx, 16:22] -= 1.8 * W_RAIN
    gen_X[miss_idx, 0:10] -= 1.2 * W_DAY
    verifier_boxes[miss_idx] = -1.0
    verifier_scores[miss_idx] = rng.uniform(0.05, 0.35, size=len(miss_idx)).astype(np.float32)
    is_clean_gt[miss_idx] = 0

    # (b) Low IoU: lệch box nặng -> đặc trưng ngược nhãn
    shift_delta = rng.uniform(68.0, 135.0, size=(len(shift_idx), 2)).astype(np.float32)
    verifier_boxes[shift_idx, 0:2] = prompt_boxes[shift_idx, 0:2] + shift_delta
    verifier_boxes[shift_idx, 2:4] = prompt_boxes[shift_idx, 2:4] + shift_delta
    gen_y[shift_idx] = 1
    gen_X[shift_idx] = _make_clean_night_rain(len(shift_idx), np.zeros(len(shift_idx), dtype=int), variant, rng)
    gen_X[shift_idx, 16:22] -= 1.6 * W_RAIN
    is_clean_gt[shift_idx] = 0

    # (c) Unlabeled ghost: nhãn y=0 nhưng vẽ dư người thật -> đặc trưng dương mạnh làm hỏng ngưỡng
    ghost_count[ghost_idx] = rng.integers(1, 4, size=len(ghost_idx))
    gen_y[ghost_idx] = 0
    gen_X[ghost_idx] = _make_clean_night_rain(len(ghost_idx), np.ones(len(ghost_idx), dtype=int), variant, rng)
    gen_X[ghost_idx, 16:22] += 1.6 * W_RAIN
    is_clean_gt[ghost_idx] = 0

    clean_pool = np.where(is_clean_gt == 1)[0]
    n_dup = int(round(len(clean_pool) * variant["dup_rate"]))
    if len(clean_pool) > n_dup + 35:
        src_dup = clean_pool[:20]
        dst_dup = clean_pool[20 : 20 + n_dup]
        chosen_src = rng.choice(src_dup, size=len(dst_dup), replace=True)
        gen_X[dst_dup] = gen_X[chosen_src] + rng.normal(0.0, 0.025, size=(len(dst_dup), DIM)).astype(np.float32)
        gen_y[dst_dup] = gen_y[chosen_src]
        prompt_boxes[dst_dup] = prompt_boxes[chosen_src]
        verifier_boxes[dst_dup] = verifier_boxes[chosen_src]
        verifier_scores[dst_dup] = verifier_scores[chosen_src]
        ghost_count[dst_dup] = 0

    val_nr_idx = np.where(honest_val_mask & (sl_all == 3))[0]
    rem_clean = clean_pool[-variant["leak_count"] :]
    leak_src = rng.choice(val_nr_idx, size=len(rem_clean), replace=True)
    gen_X[rem_clean] = X_all[leak_src] + rng.normal(0.0, 0.02, size=(len(rem_clean), DIM)).astype(np.float32)
    gen_y[rem_clean] = y_all[leak_src]

    audit_idx = np.sort(rng.choice(n_gen, size=60, replace=False))
    audit_mask = np.zeros(n_gen, dtype=bool)
    audit_mask[audit_idx] = True

    # 3. Sinh sim_pool (420 mẫu từ 3D simulator)
    # Trong Sim chưa hiệu chỉnh: các kênh đêm mưa bị phóng đại biên độ gấp `sim_exaggerate` và dịch tâm mạnh `+sim_offset`,
    # khiến model học trên raw_sim đặt trọng số quá bé và ngưỡng lệch hẳn khi đem ra dữ liệu thật;
    # sau khi chuẩn hoá theo kênh về thống kê của `unlabeled_night_rain_emb` + áp dropout_p thì khớp hoàn hảo!
    n_sim = 420
    sim_y = np.tile([0, 1], n_sim // 2).astype(np.int64)
    rng.shuffle(sim_y)
    sgn_sim = np.where(sim_y == 1, 1.0, -1.0)[:, None]
    exag = variant["sim_exaggerate"]
    soff = variant["sim_offset"]

    base_sim = rng.normal(0.0, 0.55, size=(n_sim, DIM))
    base_sim[:, 22:32] = rng.normal(0.0, 0.75, size=(n_sim, 10))
    base_sim[:, 0:7] += -sgn_sim * 0.07 * W_DAY[:7]
    base_sim[:, 10:16] += sgn_sim * 0.06 * W_OCC
    base_sim[:, 16:22] += sgn_sim * 0.72 * W_RAIN

    scale_vec = np.ones(DIM, dtype=float)
    scale_vec[16:22] = exag
    scale_vec[0:10] = 0.35
    offset_vec = np.zeros(DIM, dtype=float)
    offset_vec[16:22] = soff * W_RAIN * 2.2
    offset_vec[0:10] = soff * W_DAY * 1.4
    sim_X = (base_sim * scale_vec + offset_vec).astype(np.float32)
    # Cài 3 % khung mô phỏng bị hỏng (NaN / Inf / gai nhiễu biên độ ±45) mô phỏng lỗi render thực tế
    n_glitch = max(10, int(round(0.03 * n_sim)))
    glitch_idx = rng.choice(n_sim, size=n_glitch, replace=False)
    for k_g, gi in enumerate(glitch_idx):
        ch = int(rng.integers(0, DIM))
        if k_g % 3 == 0:
            sim_X[gi, ch] = np.nan
        elif k_g % 3 == 1:
            sim_X[gi, ch] = np.inf
        else:
            sim_X[gi, ch] = float(rng.choice([-48.0, 48.0]))

    np.savez_compressed(
        out_dir / "real_pool.npz",
        emb=X_all,
        label=y_all,
        slice_id=sl_all,
        scene_id=sc_all,
        honest_val_mask=honest_val_mask,
        leaky_val_mask=leaky_val_mask,
        unlabeled_night_rain_emb=real_unlabeled_nr,
    )
    np.savez_compressed(
        out_dir / "gen_pool.npz",
        emb=gen_X,
        label=gen_y,
        prompt_boxes=prompt_boxes,
        verifier_boxes=verifier_boxes,
        verifier_scores=verifier_scores,
        ghost_count=ghost_count,
        audit_mask=audit_mask,
        audit_is_clean=is_clean_gt[audit_mask],
    )
    np.savez_compressed(
        out_dir / "sim_pool.npz",
        emb=sim_X,
        label=sim_y,
    )

    files = ("real_pool.npz", "gen_pool.npz", "sim_pool.npz")
    hashes = {f: hashlib.sha256((out_dir / f).read_bytes()).hexdigest() for f in files}
    meta = {
        "mshv": mshv,
        "generator_version": GENERATOR_VERSION,
        "files_sha256": hashes,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return meta
