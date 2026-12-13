"""Chấm công khai lab t4d27 (CONVENTIONS mục 6.1).

Chạy lại hàm của học viên trên dữ liệu kiểm thử độc lập, không đọc results/ có sẵn.

    python evaluate.py [--submission .] [--out results/score_public.json] [--profile core|full]

Mã thoát: 0 chạy xong (dù điểm thấp) · 1 có tiêu chí lỗi thực thi · 2 lỗi môi trường hoặc tham số.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

LAB = Path(__file__).resolve().parent
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import numpy as np  # noqa: E402

LAB_ID, VERSION = "t4d27", "1.0.0"
MODULES = ("audit", "label_trust", "curation", "sim_adapt", "mixing")
FIX_NAMES = {
    "B1": ("audit", "optimism_gap"),
    "B2": ("label_trust", "box_area"),
    "B3": ("sim_adapt", "channel_mean_std"),
    "B4": ("mixing", "expected_calibration_error"),
}

# (id, dòng rubric, điểm tối đa) -> tổng D_MAX = 70.0
# R1–R4 + R6 = 45.0 điểm (nền tảng kỹ thuật rõ ràng), R5 = 25.0 điểm (trong đó 15.0 điểm là Thử thách mở CP5 chấm phân bậc trên Release Pack cuối buổi!)
CRITERIA = [
    ("R1.slice_metrics", "R1", 2.0),
    ("R1.check_scene_leakage", "R1", 2.0),
    ("R1.group_scene_split", "R1", 3.0),
    ("R2.box_iou", "R2", 3.0),
    ("R2.filter_label_trust", "R2", 3.0),
    ("R2.audit_filter_quality", "R2", 2.0),
    ("R3.cosine_sim_matrix", "R3", 2.0),
    ("R3.dedup_and_decontaminate", "R3", 3.0),
    ("R3.effective_sample_size", "R3", 2.0),
    ("R3.select_informative_budget", "R3", 3.0),
    ("R4.sanitize_sim_pool", "R4", 3.0),
    ("R4.estimate_real_gap", "R4", 3.0),
    ("R4.targeted_dr_gain", "R4", 6.0),
    ("R5.make_same_budget_mix", "R5", 3.0),
    ("R5.select_mix_ratio", "R5", 3.0),
    ("R5.calibrate_decision_threshold", "R5", 4.0),
    ("R5.open_challenge_release", "R5", 15.0),
    ("R6.B1", "R6", 2.0),
    ("R6.B2", "R6", 2.0),
    ("R6.B3", "R6", 2.0),
    ("R6.B4", "R6", 2.0),
]
D_MAX = sum(p for _, _, p in CRITERIA)


class _ExecutionError(str):
    """Lỗi thực thi hoặc import, tách biệt với sai số kết quả."""


def _err(exc: Exception) -> str:
    if isinstance(exc, NotImplementedError):
        return f"chưa làm: {exc}"
    return _ExecutionError(f"{type(exc).__name__}: {exc}")


def load_starter(starter_dir: Path) -> dict:
    for name in list(sys.modules):
        if name == "starter" or name.startswith("starter."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        "starter",
        starter_dir / "__init__.py",
        submodule_search_locations=[str(starter_dir)],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["starter"] = pkg
    spec.loader.exec_module(pkg)
    mods = {}
    for m in MODULES:
        try:
            mods[m] = importlib.import_module(f"starter.{m}")
        except Exception as exc:
            mods[m] = exc
    return mods


def load_given(ref_starter_dir: Path) -> dict:
    """Nạp bản tham chiếu để grader ẩn cô lập lỗi giữa các dòng rubric."""
    saved = {k: v for k, v in sys.modules.items() if k == "starter" or k.startswith("starter.")}
    ref = load_starter(ref_starter_dir)
    given = {b: getattr(ref[m], fn) for b, (m, fn) in FIX_NAMES.items()}
    given["ref_mods"] = ref
    for name in list(sys.modules):
        if name == "starter" or name.startswith("starter."):
            del sys.modules[name]
    sys.modules.update(saved)
    return given


def _with_patched_fixes(mods: dict, given: dict | None):
    """Context helper: tạm thay B1–B3 bằng bản đúng khi chạy R1–R5 trong grader ẩn."""
    class _Ctx:
        def __enter__(self):
            self.saved = []
            if given:
                for b, (m_name, fn_name) in FIX_NAMES.items():
                    mod = mods.get(m_name)
                    if not isinstance(mod, Exception) and b in given:
                        self.saved.append((mod, fn_name, getattr(mod, fn_name)))
                        setattr(mod, fn_name, given[b])
            return self

        def __exit__(self, *exc):
            for mod, fn_name, old_fn in self.saved:
                setattr(mod, fn_name, old_fn)

    return _Ctx()


def frac_points(npass: int, n: int) -> float:
    r = npass / n if n else 0.0
    return 1.0 if r >= 1.0 else 0.75 if r >= 0.8 else 0.5 if r >= 0.5 else 0.0


def _recall_slice(y_true: np.ndarray, y_prob: np.ndarray, slice_ids: np.ndarray, target_slice: int) -> float:
    m = (slice_ids == target_slice) & (y_true == 1)
    if int(np.sum(m)) == 0:
        return 0.0
    return float(np.mean(y_prob[m] >= 0.5))


def eval_unit_criteria(mods: dict, seed_offset: int, results: dict, given: dict | None = None) -> None:
    rng = np.random.default_rng(202612 + seed_offset)

    # R6: kiểm tra trực tiếp 3 lỗi cài sẵn B1, B2, B3 (KHÔNG dùng bản vá given!)
    # B1: optimism_gap
    try:
        m = mods["audit"]
        if isinstance(m, Exception):
            raise m
        g1 = float(m.optimism_gap(0.40, 0.72))
        g2 = float(m.optimism_gap(0.85, 0.80))
        ok = abs(g1 - 0.32) <= 1e-6 and abs(g2 - (-0.05)) <= 1e-6
        results["R6.B1"] = (1.0 if ok else 0.0, f"gap=({g1:+.3f}, {g2:+.3f})", "(+0.320, -0.050)",
                            None if ok else "dấu optimism_gap bị ngược (cần leaky - honest)")
    except Exception as exc:
        results["R6.B1"] = (0.0, "lỗi", "(+0.320, -0.050)", _err(exc))

    # B2: box_area trên hộp không giao nhau / hộp rỗng [-1,-1,-1,-1]
    try:
        m = mods["label_trust"]
        if isinstance(m, Exception):
            raise m
        b = np.array([[0.0, 0.0, 10.0, 8.0], [10.0, 10.0, 4.0, 2.0], [-1.0, -1.0, -1.0, -1.0]])
        ar = np.asarray(m.box_area(b), dtype=float)
        ok = ar.shape == (3,) and np.allclose(ar, [80.0, 0.0, 0.0], atol=1e-6)
        results["R6.B2"] = (1.0 if ok else 0.0, f"area={np.round(ar, 2).tolist()}", "[80.0, 0.0, 0.0]",
                            None if ok else "hộp âm (x2<x1, y2<y1) phải có diện tích 0.0, không nhân hai số âm thành dương")
    except Exception as exc:
        results["R6.B2"] = (0.0, "lỗi", "[80.0, 0.0, 0.0]", _err(exc))

    # B3: channel_mean_std theo từng kênh (axis=0)
    try:
        m = mods["sim_adapt"]
        if isinstance(m, Exception):
            raise m
        X_test = np.array([[0.0, 10.0, -4.0], [2.0, 20.0, -4.0], [4.0, 30.0, -4.0]])
        mu, sd = m.channel_mean_std(X_test)
        mu, sd = np.asarray(mu, dtype=float), np.asarray(sd, dtype=float)
        exp_sd = np.maximum(X_test.std(axis=0), 1e-6)
        ok = mu.shape == (3,) and sd.shape == (3,) and np.allclose(mu, [2.0, 20.0, -4.0], atol=1e-6) and np.allclose(sd, exp_sd, atol=1e-5)
        results["R6.B3"] = (1.0 if ok else 0.0, f"mean={np.round(mu, 2).tolist()}", "[2.0, 20.0, -4.0] theo kênh",
                            None if ok else "channel_mean_std phải tính riêng từng kênh (axis=0) và chặn dưới std >= 1e-6")
    except Exception as exc:
        results["R6.B3"] = (0.0, "lỗi", "mean/std theo từng kênh", _err(exc))

    # B4: expected_calibration_error phải nhân trọng số (n_b / N) cho từng khoảng
    try:
        m = mods["mixing"]
        if isinstance(m, Exception):
            raise m
        # 9 mẫu ở bin [0.8, 0.9] hoàn hảo (y=1, p=0.85 -> err=0.15) và 1 mẫu ở bin [0.0, 0.1] lệch lớn (y=1, p=0.05 -> err=0.95)
        # Trọng số đúng: 0.9 * 0.15 + 0.1 * 0.95 = 0.23; trung bình đều sai: (0.15 + 0.95)/2 = 0.55!
        yt_b4 = np.ones(10, dtype=int)
        yp_b4 = np.array([0.85] * 9 + [0.05], dtype=float)
        ece_v = float(m.expected_calibration_error(yt_b4, yp_b4, n_bins=10))
        ok = abs(ece_v - 0.23) <= 1e-5
        results["R6.B4"] = (1.0 if ok else 0.0, f"ECE={ece_v:.4f}", "0.2300 (trọng số n_b/N)",
                            None if ok else "ECE phải nhân trọng số n_b / N cho từng khoảng thay vì lấy trung bình đều")
    except Exception as exc:
        results["R6.B4"] = (0.0, "lỗi", "0.2300", _err(exc))

    # Từ đây bật bản vá B1–B4 nếu chạy trong grader ẩn để một lỗi không trừ kép
    with _with_patched_fixes(mods, given):
        # R1.slice_metrics
        try:
            m = mods["audit"]
            if isinstance(m, Exception):
                raise m
            yt = np.array([1, 1, 0, 0, 1, 1, 1, 0])
            ys = np.array([0.9, 0.8, 0.2, 0.7, 0.2, 0.6, 0.1, 0.1])
            sl = np.array([0, 0, 0, 0, 3, 3, 3, 3])
            out = m.slice_metrics(yt, ys, sl, threshold=0.5)
            dc_r = out["per_slice"]["day_clear"]["recall"]
            nr_r = out["per_slice"]["night_rain"]["recall"]
            mac = out["macro_recall"]
            ok = (abs(dc_r - 1.0) <= 1e-6 and abs(nr_r - 1.0 / 3.0) <= 1e-6
                  and abs(mac - (1.0 + 1.0 / 3.0) / 2.0) <= 1e-6
                  and out["per_slice"]["day_occluded"]["count"] == 0)
            results["R1.slice_metrics"] = (1.0 if ok else 0.0, f"DC={dc_r:.3f}, NR={nr_r:.3f}, macro={mac:.3f}",
                                           "DC=1.000, NR=0.333, macro=0.667", None if ok else "sai công thức slice_metrics")
        except Exception as exc:
            results["R1.slice_metrics"] = (0.0, "lỗi", "DC=1.000, NR=0.333", _err(exc))

        # R1.check_scene_leakage
        try:
            m = mods["audit"]
            if isinstance(m, Exception):
                raise m
            c1 = m.check_scene_leakage(np.array([1, 1, 2, 3]), np.array([2, 4, 4, 3, 5]))
            c2 = m.check_scene_leakage(np.array([1, 2]), np.array([3, 4]))
            ok = (c1["shared_scene_count"] == 2 and c1["leaked_val_frames"] == 2
                  and abs(c1["leaked_val_ratio"] - 0.4) <= 1e-6 and c1["has_leakage"] is True
                  and c2["shared_scene_count"] == 0 and c2["has_leakage"] is False)
            results["R1.check_scene_leakage"] = (1.0 if ok else 0.0, f"shared={c1['shared_scene_count']}, ratio={c1['leaked_val_ratio']:.2f}",
                                                 "shared=2, ratio=0.40, clean=False", None if ok else "sai kết quả check_scene_leakage")
        except Exception as exc:
            results["R1.check_scene_leakage"] = (0.0, "lỗi", "shared=2, ratio=0.40", _err(exc))

        # R1.group_scene_split
        try:
            m = mods["audit"]
            if isinstance(m, Exception):
                raise m
            sc = np.repeat(np.arange(20), 5)
            vm1 = np.asarray(m.group_scene_split(sc, val_ratio=0.25, seed=7 + seed_offset), dtype=bool)
            vm2 = np.asarray(m.group_scene_split(sc, val_ratio=0.25, seed=7 + seed_offset), dtype=bool)
            shared = set(sc[~vm1].tolist()) & set(sc[vm1].tolist())
            n_val_sc = len(set(sc[vm1].tolist()))
            ok = vm1.shape == sc.shape and np.array_equal(vm1, vm2) and len(shared) == 0 and n_val_sc == 5
            results["R1.group_scene_split"] = (1.0 if ok else 0.0, f"val_scenes={n_val_sc}, overlap={len(shared)}",
                                               "val_scenes=5, overlap=0, tất định", None if ok else "cảnh bị xẻ đôi hoặc sai tỷ lệ")
        except Exception as exc:
            results["R1.group_scene_split"] = (0.0, "lỗi", "val_scenes=5, overlap=0", _err(exc))

        # R2.box_iou
        try:
            m = mods["label_trust"]
            if isinstance(m, Exception):
                raise m
            ba = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10], [5, 5, 15, 15]], dtype=float)
            bb = np.array([[5, 0, 15, 10], [20, 20, 30, 30], [-1, -1, -1, -1], [5, 5, 15, 15]], dtype=float)
            ious = np.asarray(m.box_iou(ba, bb), dtype=float)
            ok = ious.shape == (4,) and np.allclose(ious, [1.0 / 3.0, 0.0, 0.0, 1.0], atol=1e-5)
            results["R2.box_iou"] = (1.0 if ok else 0.0, f"ious={np.round(ious, 3).tolist()}", "[0.333, 0.0, 0.0, 1.0]",
                                     None if ok else "sai IoU hoặc chưa xử lý hộp rỗng/không giao")
        except Exception as exc:
            results["R2.box_iou"] = (0.0, "lỗi", "[0.333, 0.0, 0.0, 1.0]", _err(exc))

        # R2.filter_label_trust
        try:
            m = mods["label_trust"]
            if isinstance(m, Exception):
                raise m
            gp = {
                "prompt_boxes": np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], dtype=float),
                "verifier_boxes": np.array([[0, 0, 10, 10], [-1, -1, -1, -1], [8, 0, 18, 10], [0, 0, 10, 10]], dtype=float),
                "verifier_scores": np.array([0.90, 0.20, 0.85, 0.92]),
                "ghost_count": np.array([0, 2, 1, 2]),
            }
            km, rep = m.filter_label_trust(gp, min_iou=0.60, min_score=0.55, max_ghosts=0)
            ok = (np.array_equal(km, [True, False, False, False])
                  and rep["kept"] == 1 and rep["dropped_missing"] == 1
                  and rep["dropped_low_iou"] == 1 and rep["dropped_ghost"] == 1)
            results["R2.filter_label_trust"] = (1.0 if ok else 0.0, f"kept={rep['kept']}, miss={rep['dropped_missing']}, iou={rep['dropped_low_iou']}, ghost={rep['dropped_ghost']}",
                                                "kept=1, miss=1, iou=1, ghost=1", None if ok else "sai thứ tự ưu tiên hoặc điều kiện lọc")
        except Exception as exc:
            results["R2.filter_label_trust"] = (0.0, "lỗi", "kept=1, miss=1, iou=1, ghost=1", _err(exc))

        # R2.audit_filter_quality
        try:
            m = mods["label_trust"]
            if isinstance(m, Exception):
                raise m
            km = np.array([True, True, False, False, True, False])
            am = np.array([True, True, True, True, False, True])
            gt = np.array([1, 0, 0, 0, 0])  # 5 mẫu trong audit: giữ [T, T, F, F, F] -> 2 giữ (1 sạch, 1 bẩn); 4 bẩn (loại 3)
            aq = m.audit_filter_quality(km, am, gt)
            ok = (aq["kept_in_audit"] == 2 and abs(aq["clean_precision_kept"] - 0.5) <= 1e-6
                  and abs(aq["dirty_rejection_recall"] - 0.75) <= 1e-6 and abs(aq["residual_noise_rate"] - 0.5) <= 1e-6)
            results["R2.audit_filter_quality"] = (1.0 if ok else 0.0, f"prec={aq['clean_precision_kept']:.2f}, rej={aq['dirty_rejection_recall']:.2f}",
                                                  "prec=0.50, rej=0.75", None if ok else "sai tính toán trên tập con audit_mask")
        except Exception as exc:
            results["R2.audit_filter_quality"] = (0.0, "lỗi", "prec=0.50, rej=0.75", _err(exc))

        # R3.cosine_sim_matrix
        try:
            m = mods["curation"]
            if isinstance(m, Exception):
                raise m
            A = np.array([[3.0, 0.0], [0.0, 0.0]])
            B = np.array([[1.0, 1.0], [0.0, 5.0]])
            S_mat = np.asarray(m.cosine_sim_matrix(A, B), dtype=float)
            exp = np.array([[1.0 / math.sqrt(2.0), 0.0], [0.0, 0.0]])
            ok = S_mat.shape == (2, 2) and np.allclose(S_mat, exp, atol=1e-5)
            results["R3.cosine_sim_matrix"] = (1.0 if ok else 0.0, f"shape={S_mat.shape}, S00={S_mat[0,0]:.3f}",
                                               "S=[[0.707, 0.0], [0.0, 0.0]]", None if ok else "sai cosine hoặc chia 0 ở vector không")
        except Exception as exc:
            results["R3.cosine_sim_matrix"] = (0.0, "lỗi", "S=[[0.707, 0.0], [0.0, 0.0]]", _err(exc))

        # R3.dedup_and_decontaminate
        try:
            m = mods["curation"]
            if isinstance(m, Exception):
                raise m
            X_c = np.array([
                [1.0, 0.0, 0.0],   # 0: sạch, giữ
                [0.999, 0.02, 0.0],  # 1: trùng với 0 -> loại dup
                [0.0, 1.0, 0.0],   # 2: trùng với val -> loại leak
                [0.0, 0.0, 1.0],   # 3: bị candidate_mask=False bỏ sẵn
                [-1.0, 0.0, 0.0],  # 4: hướng ngược 0 -> giữ
            ])
            cand = np.array([True, True, True, False, True])
            V_c = np.array([[0.0, 0.998, 0.02]])
            fk, st = m.dedup_and_decontaminate(X_c, cand, V_c, dup_thresh=0.95, leak_thresh=0.95)
            ok = (np.array_equal(fk, [True, False, False, False, True])
                  and st["candidates_in"] == 4 and st["dropped_val_leak"] == 1
                  and st["dropped_duplicate"] == 1 and st["kept_final"] == 2)
            results["R3.dedup_and_decontaminate"] = (1.0 if ok else 0.0, f"kept={st['kept_final']}, leak={st['dropped_val_leak']}, dup={st['dropped_duplicate']}",
                                                     "kept=2, leak=1, dup=1", None if ok else "sai khử rò rỉ hoặc khử trùng tham lam")
        except Exception as exc:
            results["R3.dedup_and_decontaminate"] = (0.0, "lỗi", "kept=2, leak=1, dup=1", _err(exc))

        # R3.effective_sample_size
        try:
            m = mods["curation"]
            if isinstance(m, Exception):
                raise m
            w_slide = np.array([1.0] * 980 + [10.0] * 20)
            ess1 = float(m.effective_sample_size(w_slide))
            ess0 = float(m.effective_sample_size(np.zeros(5)))
            exp1 = (1180.0 ** 2) / 2980.0
            ok = abs(ess1 - exp1) <= 1e-3 and ess0 == 0.0
            results["R3.effective_sample_size"] = (1.0 if ok else 0.0, f"ESS={ess1:.2f}", f"ESS={exp1:.2f} (ví dụ Slide 95)",
                                                   None if ok else "sai công thức Kish ESS")
        except Exception as exc:
            results["R3.effective_sample_size"] = (0.0, "lỗi", "ESS=467.25", _err(exc))

        # R3.select_informative_budget
        try:
            m = mods["curation"]
            if isinstance(m, Exception):
                raise m
            y_b = np.array([1, 1, 1, 1, 0, 0, 0, 0])
            p_b = np.array([0.50, 0.48, 0.95, 0.99, 0.52, 0.45, 0.05, 0.01])
            km_b = np.ones(8, dtype=bool)
            sel_b = np.asarray(m.select_informative_budget(y_b, p_b, km_b, budget_k=4, min_class_ratio=0.50), dtype=bool)
            ok = int(np.sum(sel_b)) == 4 and int(np.sum(sel_b & (y_b == 1))) == 2 and int(np.sum(sel_b & (y_b == 0))) == 2 and np.array_equal(np.where(sel_b)[0], [0, 1, 4, 5])
            results["R3.select_informative_budget"] = (1.0 if ok else 0.0, f"idx={np.where(sel_b)[0].tolist()}", "[0, 1, 4, 5]",
                                                       None if ok else "sai chọn mẫu bất định cao nhất có cân bằng lớp")
        except Exception as exc:
            results["R3.select_informative_budget"] = (0.0, "lỗi", "[0, 1, 4, 5]", _err(exc))

        # R4.sanitize_sim_pool
        try:
            m = mods["sim_adapt"]
            if isinstance(m, Exception):
                raise m
            S_g = np.array([[1.0, 2.0], [np.nan, 1.0], [1.0, np.inf], [25.0, 0.0], [-2.0, 3.0]])
            y_g = np.array([1, 0, 1, 0, 1])
            cX, cy, st = m.sanitize_sim_pool(S_g, y_g, max_abs=20.0)
            ok = cX.shape == (2, 2) and len(cy) == 2 and st["dropped_nonfinite"] == 2 and st["dropped_outlier"] == 1 and st["kept"] == 2
            results["R4.sanitize_sim_pool"] = (1.0 if ok else 0.0, f"kept={st['kept']}, nf={st['dropped_nonfinite']}, out={st['dropped_outlier']}",
                                               "kept=2, nf=2, out=1", None if ok else "chưa loại sạch NaN/Inf hoặc outlier vượt max_abs")
        except Exception as exc:
            results["R4.sanitize_sim_pool"] = (0.0, "lỗi", "kept=2, nf=2, out=1", _err(exc))

        # R4.estimate_real_gap
        try:
            m = mods["sim_adapt"]
            if isinstance(m, Exception):
                raise m
            S_u = rng.normal(3.0, 2.0, size=(200, 6))
            R_u = rng.normal(-1.0, 0.8, size=(300, 6))
            drop_mask = rng.random(R_u.shape) < 0.25
            R_u[drop_mask] = 0.0
            gs = m.estimate_real_gap(S_u, R_u)
            true_drop = float(np.mean(drop_mask))
            ok = (abs(gs["dropout_p"] - true_drop) <= 1e-4
                  and np.allclose(np.mean(gs["real_active_mean"]), -1.0, atol=0.15)
                  and np.allclose(np.mean(gs["real_active_std"]), 0.8, atol=0.15)
                  and gs["mean_l2_gap"] > 8.0)
            results["R4.estimate_real_gap"] = (1.0 if ok else 0.0, f"drop={gs['dropout_p']:.3f}, gap={gs['mean_l2_gap']:.2f}",
                                               f"drop={true_drop:.3f}, active_mean≈-1.0, active_std≈0.8",
                                               None if ok else "cần tính active mean/std trên các phần tử chưa bị rớt (|x|>zero_tol)")
        except Exception as exc:
            results["R4.estimate_real_gap"] = (0.0, "lỗi", "khớp dropout_p và active mean/std", _err(exc))

        # R5.make_same_budget_mix
        try:
            m = mods["mixing"]
            if isinstance(m, Exception):
                raise m
            rX, ry = rng.normal(size=(100, 4)), rng.integers(0, 2, size=100)
            sX, sy = rng.normal(size=(250, 4)), rng.integers(0, 2, size=250)
            Xm, ym, wm = m.make_same_budget_mix(rX, ry, sX, sy, 0.30)
            X0, y0, w0 = m.make_same_budget_mix(rX, ry, sX, sy, 0.0)
            ok = (Xm.shape == (350, 4) and len(ym) == 350
                  and abs(float(np.sum(wm)) - 100.0) <= 1e-6
                  and abs(float(np.sum(wm[:100])) - 70.0) <= 1e-6
                  and abs(float(np.sum(wm[100:])) - 30.0) <= 1e-6
                  and X0.shape == (100, 4) and abs(float(np.sum(w0)) - 100.0) <= 1e-6)
            results["R5.make_same_budget_mix"] = (1.0 if ok else 0.0, f"sum_w={float(np.sum(wm)):.1f} (real={float(np.sum(wm[:100])):.1f}, synth={float(np.sum(wm[100:])):.1f})",
                                                  "tổng trọng số = 100.0 (70.0 thật + 30.0 sinh)", None if ok else "sai trọng số ngân sách cố định")
        except Exception as exc:
            results["R5.make_same_budget_mix"] = (0.0, "lỗi", "tổng trọng số = len(real_y)", _err(exc))

        # R5.select_mix_ratio
        try:
            m = mods["mixing"]
            if isinstance(m, Exception):
                raise m
            rows = [
                {"alpha": 0.0, "day_clear_f1": 0.950, "day_clear_recall": 0.950, "night_rain_recall": 0.35},
                {"alpha": 0.2, "day_clear_f1": 0.942, "day_clear_recall": 0.945, "night_rain_recall": 0.78},
                {"alpha": 0.4, "day_clear_f1": 0.935, "day_clear_recall": 0.940, "night_rain_recall": 0.84},
                {"alpha": 0.6, "day_clear_f1": 0.938, "day_clear_recall": 0.940, "night_rain_recall": 0.84},
                {"alpha": 0.8, "day_clear_f1": 0.810, "day_clear_recall": 0.960, "night_rain_recall": 0.93},  # recall cao nhưng F1 sập!
            ]
            sel = m.select_mix_ratio(rows, max_day_drop=0.02)
            ok = (abs(sel["selected_alpha"] - 0.4) <= 1e-6
                  and sel["rejected_alphas"] == [0.8]
                  and abs(sel["selected_night_rain_recall"] - 0.84) <= 1e-6)
            results["R5.select_mix_ratio"] = (1.0 if ok else 0.0, f"selected={sel['selected_alpha']}, rejected={sel['rejected_alphas']}",
                                              "selected=0.4, rejected=[0.8] (chặn F1 sập dù recall cao)", None if ok else "sai ngưỡng bảo vệ F1 ban ngày hoặc hoà chọn alpha nhỏ hơn")
        except Exception as exc:
            results["R5.select_mix_ratio"] = (0.0, "lỗi", "selected=0.4, rejected=[0.8]", _err(exc))

        # R5.calibrate_decision_threshold
        try:
            m = mods["mixing"]
            if isinstance(m, Exception):
                raise m
            # day_clear âm có prob=0.42 -> ngưỡng 0.40 dính FPR 100%, phải nâng ngưỡng >= 0.45 để FPR <= 0.05!
            yt_c = np.array([0, 0, 0, 0, 1, 1, 1, 0])
            yp_c = np.array([0.42, 0.38, 0.10, 0.12, 0.55, 0.62, 0.48, 0.20])
            sl_c = np.array([0, 0, 0, 0, 3, 3, 3, 3])
            cal = m.calibrate_decision_threshold(yt_c, yp_c, sl_c, max_day_fpr=0.05)
            ok = abs(cal["threshold"] - 0.45) <= 1e-6 and cal["day_clear_fpr"] <= 0.05 and abs(cal["night_rain_f1"] - 1.0) <= 1e-6
            results["R5.calibrate_decision_threshold"] = (1.0 if ok else 0.0, f"th={cal['threshold']}, fpr={cal['day_clear_fpr']:.2f}, nr_f1={cal['night_rain_f1']:.2f}",
                                                          "th=0.45, fpr=0.00, nr_f1=1.00", None if ok else "sai tìm ngưỡng tối ưu F1 đêm mưa dưới ràng buộc FPR ban ngày")
        except Exception as exc:
            results["R5.calibrate_decision_threshold"] = (0.0, "lỗi", "th=0.45, fpr=0.00", _err(exc))


def _f1_bin(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return float(2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0


def _ece_clean(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(m))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[m])) - float(np.mean(y_prob[m])))
    return float(ece)


def eval_open_challenge(mods: dict, pack_zip: Path | None, datasets: list[tuple[str, Path, dict]], results: dict) -> None:
    """Chấm phân bậc liên tục (0..15 điểm) cho Thử thách mở `build_v2_recipe` trên Release Pack E1–E5 (hoặc preview P1/P2)."""
    from lib.io import load_pack
    from lib.model import DetectorHead, train_detector_head

    mx = mods["mixing"]
    if isinstance(mx, Exception):
        results["R5.open_challenge_release"] = (0.0, "lỗi", "build_v2_recipe tổng quát tốt trên gói Release", _err(mx))
        return

    def _score_one(name: str, R: dict, G: dict, S: dict, T: dict | None) -> tuple[float, str]:
        hv = R["honest_val_mask"].astype(bool)
        X_tr, y_tr, sl_tr = R["emb"][~hv], R["label"][~hv], R["slice_id"][~hv]
        X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]
        out = mx.build_v2_recipe(X_tr, y_tr, sl_tr, X_va, y_va, sl_va, R["unlabeled_night_rain_emb"], G, S["emb"], S["label"])
        w = np.asarray(out["w"], dtype=float).ravel()
        b = float(out["b"])
        th = float(out["threshold"])
        head = DetectorHead(w=w, b=b)

        # Đánh giá trên tập TEST ẩn (nếu có trong Release Pack), ngược lại dùng real_val để preview
        X_te = T["emb"] if T is not None else X_va
        y_te = T["label"] if T is not None else y_va
        sl_te = T["slice_id"] if T is not None else sl_va

        m_base = train_detector_head(X_tr, y_tr)
        p_base = m_base.predict_proba(X_te)
        p_new = head.predict_proba(X_te)
        dc_m = sl_te == 0
        nr_m = sl_te == 3

        base_dc_f1 = _f1_bin(y_te[dc_m], (p_base[dc_m] >= 0.5).astype(int))
        new_dc_f1 = _f1_bin(y_te[dc_m], (p_new[dc_m] >= th).astype(int))
        new_nr_f1 = _f1_bin(y_te[nr_m], (p_new[nr_m] >= th).astype(int))
        ece = _ece_clean(y_te, p_new)

        # Thang điểm phân bậc liên tục (0.0 .. 1.0):
        # - NR F1: <0.55 -> 0, 0.55..0.93 -> tuyến tính 0..1.0
        # - Phạt nặng nếu làm tụt F1 ban ngày quá 0.025 (mỗi 0.01 tụt thêm trừ 0.12)
        # - Phạt hiệu chuẩn nếu ECE > 0.06 (mỗi 0.01 vượt trừ 0.05)
        nr_score = float(np.clip((new_nr_f1 - 0.55) / (0.93 - 0.55), 0.0, 1.0))
        dc_pen = max(0.0, (base_dc_f1 - 0.025) - new_dc_f1) * 12.0
        ece_pen = max(0.0, ece - 0.06) * 5.0
        frac = float(np.clip(nr_score - dc_pen - ece_pen, 0.0, 1.0))
        return frac, f"{name}: NR_F1={new_nr_f1:.2f}, DC_F1={new_dc_f1:.2f}(base {base_dc_f1:.2f}), ECE={ece:.3f} → {frac*100:.0f}%"

    fracs, notes = [], []
    err = None
    try:
        if pack_zip is not None and Path(pack_zip).is_file():
            with tempfile.TemporaryDirectory() as tmp:
                with zipfile.ZipFile(pack_zip, "r") as zf:
                    zf.extractall(tmp)
                mf = json.loads((Path(tmp) / "pack_manifest.json").read_text(encoding="utf-8"))
                for sname in mf["scenarios"]:
                    sd = Path(tmp) / sname
                    R = dict(np.load(sd / "real_pool.npz", allow_pickle=False))
                    G = dict(np.load(sd / "gen_pool.npz", allow_pickle=False))
                    S = dict(np.load(sd / "sim_pool.npz", allow_pickle=False))
                    T = dict(np.load(sd / "hidden_test.npz", allow_pickle=False))
                    fr, note = _score_one(sname, R, G, S, T)
                    fracs.append(fr)
                    notes.append(note)
        else:
            for name, path, _ in datasets:
                pk = load_pack(path)
                fr, note = _score_one(name, pk.real, pk.gen, pk.sim, None)
                fracs.append(fr)
                notes.append(note)
    except Exception as exc:
        err = _err(exc)

    mean_frac = float(np.mean(fracs)) if fracs else 0.0
    label = "Release Pack E1–E5" if (pack_zip and Path(pack_zip).is_file()) else "Preview công khai (chấm chính thức bằng --pack cuối buổi)"
    results["R5.open_challenge_release"] = (mean_frac, "; ".join(notes) if notes else "lỗi", f"Điểm phân bậc liên tục trên {label}", err)


def eval_datasets(mods: dict, datasets: list[tuple[str, Path, dict]], results: dict, given: dict | None = None, pack_zip: Path | None = None) -> None:
    from lib.io import load_pack
    from lib.model import train_detector_head

    dr_ok = 0
    dr_meas = []
    err_r4 = None

    with _with_patched_fixes(mods, given):
        for idx, (name, path, _) in enumerate(datasets):
            pack = load_pack(path)
            R, S = pack.real, pack.sim
            hv = R["honest_val_mask"].astype(bool)
            X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
            X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]
            n_r = float(len(y_tr))

            # R4.targeted_dr_gain
            try:
                sa = mods["sim_adapt"]
                if isinstance(sa, Exception):
                    raise sa
                csX, csy, _ = sa.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
                gs = sa.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
                sim_dr = np.asarray(sa.apply_targeted_dr(csX, gs, seed=100 + idx), dtype=float)

                w_fixed = np.concatenate([np.full(len(y_tr), 0.65), np.full(len(csy), 0.35 * n_r / len(csy))])
                m_raw = train_detector_head(np.vstack([X_tr, csX]), np.concatenate([y_tr, csy]), w_fixed)
                m_dr = train_detector_head(np.vstack([X_tr, sim_dr]), np.concatenate([y_tr, csy]), w_fixed)
                nr_raw = _recall_slice(y_va, m_raw.predict_proba(X_va), sl_va, 3)
                nr_dr = _recall_slice(y_va, m_dr.predict_proba(X_va), sl_va, 3)
                dc_dr = _recall_slice(y_va, m_dr.predict_proba(X_va), sl_va, 0)
                passed = (nr_dr - nr_raw >= 0.25) and (nr_dr >= 0.65) and (dc_dr >= 0.88)
                dr_ok += int(passed)
                dr_meas.append(f"{name}: NR {nr_raw:.2f}→{nr_dr:.2f}")
            except Exception as exc:
                err_r4 = err_r4 or _err(exc)
                dr_meas.append(f"{name}: lỗi")

        eval_open_challenge(mods, pack_zip, datasets, results)

    n = len(datasets)
    results["R4.targeted_dr_gain"] = (
        frac_points(dr_ok, n),
        "; ".join(dr_meas),
        f"Targeted DR tăng Recall đêm mưa >= +0.25 so với Sim gốc trên {n} bộ dữ liệu",
        err_r4,
    )


def git_commit(path: Path) -> str:
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 and len(r.stdout.strip()) == 40 else "0" * 40


def frozen_violations(submission: Path) -> list[str]:
    frozen = LAB / "FROZEN.sha256"
    if not frozen.is_file():
        return []
    bad = []
    for line in frozen.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            p = submission / rel.strip()
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                bad.append(f"tệp frozen bị sửa hoặc thiếu: {rel.strip()}")
    return bad


def public_datasets() -> list[tuple[str, Path, dict]]:
    out = []
    for name in ("P1", "P2"):
        p = LAB / "tests" / "fixtures" / name
        if (p / "meta.json").is_file():
            out.append((name, p, {}))
    return out


def evaluate(submission: Path, datasets: list[tuple[str, Path, dict]], seed_offset: int = 0, given: dict | None = None, pack_zip: Path | None = None) -> list[dict]:
    mods = load_starter(submission / "starter")
    raw: dict[str, tuple[float, str, str, str | None]] = {}
    eval_unit_criteria(mods, seed_offset, raw, given=given)
    eval_datasets(mods, datasets, raw, given=given, pack_zip=pack_zip)

    checks = []
    for cid, row, max_pts in CRITERIA:
        frac, measured, expected, err = raw.get(cid, (0.0, "chưa chạy", "", "thiếu tiêu chí"))
        pts = round(max_pts * float(frac), 2)
        if isinstance(err, _ExecutionError):
            status = "error"
            reason = str(err)
        elif pts >= max_pts - 1e-6:
            status = "pass"
            reason = "Đạt yêu cầu"
        else:
            status = "fail"
            reason = str(err) if err else "Kết quả chưa khớp kỳ vọng"
        checks.append({
            "id": cid,
            "rubric_row": row,
            "status": status,
            "points": pts,
            "max_points": max_pts,
            "measured": measured,
            "expected": expected,
            "reason": reason,
            "evidence": f"starter/{MODULES[0]}.py",
        })
    return checks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Chấm công khai lab t4d27")
    ap.add_argument("--submission", default=".")
    ap.add_argument("--out", default="results/score_public.json")
    ap.add_argument("--profile", choices=["core", "full"], default="core")
    ap.add_argument("--pack", default=None, help="Đường dẫn tới gói chấm ẩn .zip phát hành cuối buổi trên GitHub Releases")
    args = ap.parse_args(argv)

    sub = Path(args.submission).resolve()
    if not (sub / "starter").is_dir():
        print(f"Không tìm thấy thư mục starter/ trong {sub}", file=sys.stderr)
        return 2

    pack_zip = Path(args.pack).resolve() if args.pack else None
    if pack_zip is not None and not pack_zip.is_file():
        print(f"Không tìm thấy tệp gói chấm ẩn: {pack_zip}", file=sys.stderr)
        return 2

    t0 = time.monotonic()
    checks = evaluate(sub, public_datasets(), seed_offset=0, given=None, pack_zip=pack_zip)
    violations = frozen_violations(sub) if sub == LAB else []
    d_points = round(sum(c["points"] for c in checks), 2)
    payload = {
        "lab": LAB_ID,
        "version": VERSION,
        "commit": git_commit(sub),
        "mode": "public",
        "profile": args.profile,
        "llm_mode": "none",
        "checks": checks,
        "rule_violations": violations,
        "d_points": d_points,
        "d_max": D_MAX,
        "seconds": round(time.monotonic() - t0, 2),
    }
    out_path = Path(args.out) if Path(args.out).is_absolute() else (sub / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for c in checks:
        mark = "ĐẠT " if c["status"] == "pass" else ("LỖI " if c["status"] == "error" else "TRƯỢT")
        print(f"{mark} {c['id']:28s} {c['points']:4.1f}/{c['max_points']:4.1f}  {c['measured']}"
              + (f"  → {c['reason']}" if c["status"] != "pass" else ""))
    if violations:
        for v in violations:
            print(f"VI PHẠM: {v}")
    print(f"\nĐiểm máy chấm thử (public): {d_points}/{D_MAX}")
    has_exec_err = any(c["status"] == "error" for c in checks)
    return 1 if has_exec_err else 0


if __name__ == "__main__":
    sys.exit(main())
