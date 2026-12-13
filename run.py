"""CLI duy nhất của lab t4d27 (Buổi 12: Dữ liệu tổng hợp & Sim-to-Real cho ca hiếm).

    python run.py preflight [--json]     kiểm tra Python, các gói, MSHV, dữ liệu
    python run.py gen-data [--mshv X]    sinh gói dữ liệu riêng vào data/my_data/
    python run.py check CP<n>            chạy test của một checkpoint (CP0–CP6)
    python run.py test                   chạy toàn bộ test công khai
    python run.py all                    chạy CP1–CP5 trên dữ liệu riêng, ghi results/
    python run.py hint CP<n>             in gợi ý của checkpoint (GUIDE.md)
    python run.py init-report            chép mẫu báo cáo sang submission/
    python run.py submit-check           kiểm tra hồ sơ trước khi nộp
    python run.py clean                  xoá tệp tạm (không xoá results/, submission/)

Mã thoát: 0 OK · 1 chưa đạt/thiếu điều kiện · 2 lỗi dùng lệnh.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

LAB = Path(__file__).resolve().parent
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

RES = LAB / "results"
SUB = LAB / "submission"
MY_DATA = LAB / "data" / "my_data"
CP_TESTS = {
    "CP1": ["tests/test_cp1_audit.py"],
    "CP2": ["tests/test_cp2_label_trust.py"],
    "CP3": ["tests/test_cp3_curation.py"],
    "CP4": ["tests/test_cp4_sim_adapt.py"],
    "CP5": ["tests/test_cp5_mixing.py"],
}
PIPELINE_CPS = tuple(CP_TESTS)
EVIDENCE_FILES = (
    "cp1_audit.json",
    "cp2_label_trust.json",
    "cp3_curation.json",
    "cp4_sim_adapt.json",
    "cp5_mixing.json",
    "candidate_v2.json",
    "fig_cp1_slices.png",
    "fig_cp3_funnel.png",
    "fig_cp4_sim_dr.png",
    "fig_cp5_mixing.png",
)
SECRET = re.compile(r"(sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY)")
ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04


def read_mshv() -> str:
    p = LAB / "MSHV.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else ""


def valid_mshv(m: str) -> bool:
    return 4 <= len(m) <= 20 and m.isalnum()


def cmd_preflight(args) -> int:
    checks = []

    def add(name, ok, hint=""):
        checks.append({"check": name, "ok": bool(ok), "hint": "" if ok else hint})

    add("python", (3, 11) <= sys.version_info[:2] < (3, 14), "Cần Python 3.11–3.13 (khuyến nghị 3.12)")
    pins = dict(re.findall(r'"([A-Za-z0-9_-]+)==([^"]+)"', (LAB / "pyproject.toml").read_text(encoding="utf-8")))
    for pkg in ("numpy", "matplotlib", "pytest"):
        try:
            mod = __import__(pkg)
            add(f"{pkg}=={pins[pkg]}", mod.__version__ == pins[pkg], f"đang có {mod.__version__}: chạy make setup")
        except ImportError:
            add(f"{pkg}=={pins[pkg]}", False, "chưa cài: chạy make setup")
    m = read_mshv()
    add("MSHV.txt", valid_mshv(m), "ghi mã số học viên (4–20 ký tự chữ/số) vào MSHV.txt")
    if (MY_DATA / "meta.json").exists():
        from lib.io import check_hashes
        meta = json.loads((MY_DATA / "meta.json").read_text(encoding="utf-8"))
        add("data/my_data hash", not check_hashes(MY_DATA), "dữ liệu đã đổi: chạy lại python run.py gen-data")
        add("data/my_data khớp MSHV", meta.get("mshv") == m, "dữ liệu sinh từ MSHV khác: chạy lại python run.py gen-data")
    else:
        add("data/my_data", False, "chưa có dữ liệu: chạy python run.py gen-data")
    try:
        RES.mkdir(exist_ok=True)
        (RES / ".write_test").write_text("x", encoding="utf-8")
        (RES / ".write_test").unlink()
        add("ghi results/", True)
    except OSError:
        add("ghi results/", False, "không ghi được results/")

    ok = all(c["ok"] for c in checks)
    (RES / "preflight.json").write_text(json.dumps({"ok": ok, "checks": checks}, indent=2, ensure_ascii=False),
                                        encoding="utf-8")
    if args.json:
        print(json.dumps({"ok": ok, "checks": checks}, ensure_ascii=False, indent=2))
    else:
        for c in checks:
            print(f"{'ĐẠT     ' if c['ok'] else 'CHƯA ĐẠT'} {c['check']}" + (f"  → {c['hint']}" if c["hint"] else ""))
    return 0 if ok else 1


def cmd_gen_data(args) -> int:
    mshv = args.mshv or read_mshv()
    if not valid_mshv(mshv):
        print("MSHV trống hoặc không hợp lệ: ghi vào MSHV.txt hoặc dùng --mshv", file=sys.stderr)
        return 2
    if args.mshv and args.mshv != read_mshv():
        (LAB / "MSHV.txt").write_text(args.mshv + "\n", encoding="utf-8")
    sys.path.insert(0, str(LAB / "data"))
    import generate
    if MY_DATA.exists():
        shutil.rmtree(MY_DATA)
    seed = generate.seed_from_mshv(mshv)
    generate.generate(MY_DATA, generate.variant_from_seed(seed), seed, mshv)
    print(f"Đã sinh gói dữ liệu cho MSHV {mshv} tại data/my_data/")
    return 0


def pytest_run(paths, extra=()) -> int:
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", *extra, *paths]
    return subprocess.run(cmd, cwd=LAB).returncode


def section(text: str, title: str) -> str:
    m = re.search(rf"^##+ {re.escape(title)}.*?$(.*?)(?=^## |\Z)", text, re.S | re.M)
    return m.group(1) if m else ""


def predictions_complete(text: str) -> bool:
    rows = re.findall(r"^\s*\|\s*([1-5])\s*\|[^|\n]*\|([^\n]*)$", section(text, "1. Dự đoán"), re.M)
    return (sorted(i for i, _ in rows) == list("12345")
            and all(answer.strip().rstrip("|").strip() and "_(điền)_" not in answer for _, answer in rows))


def cmd_check(args) -> int:
    cp = args.cp.upper()
    if cp == "CP0":
        rc = cmd_preflight(argparse.Namespace(json=False))
        rep = SUB / "REPORT.md"
        pred = rep.is_file() and predictions_complete(rep.read_text(encoding="utf-8"))
        print(f"{'ĐẠT     ' if pred else 'CHƯA ĐẠT'} mục Dự đoán trong submission/REPORT.md"
              + ("" if pred else "  → chạy python run.py init-report rồi điền 5 dự đoán"))
        return 0 if rc == 0 and pred else 1
    if cp == "CP6":
        return cmd_submit_check(args)
    if cp not in CP_TESTS:
        print(f"Không có checkpoint {args.cp}. Dùng CP0–CP6.", file=sys.stderr)
        return 2
    rc = pytest_run(CP_TESTS[cp])
    print(f"\n{cp}: {'ĐẠT' if rc == 0 else 'CHƯA ĐẠT'}" + ("" if rc == 0 else f"  → python run.py hint {cp}"))
    return 0 if rc == 0 else 1


def cmd_test(args) -> int:
    return pytest_run(["tests"])


def cmd_hint(args) -> int:
    text = (LAB / "GUIDE.md").read_text(encoding="utf-8")
    s = section(text, args.cp.upper())
    if not s:
        print(f"Không có gợi ý cho {args.cp}", file=sys.stderr)
        return 2
    print(s.strip())
    return 0


def step(name, fn, status):
    try:
        fn()
        status[name] = "ok"
        print(f"ĐẠT      {name}")
    except NotImplementedError as exc:
        status[name] = f"todo: {exc}"
        print(f"CHƯA LÀM {name}: {exc}")
    except Exception as exc:
        status[name] = f"error: {type(exc).__name__}: {exc}"
        print(f"LỖI      {name}: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=3)


def starter_hashes() -> dict[str, str]:
    files = sorted((LAB / "starter").glob("*.py"))
    return {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}


def evidence_hash(path: Path) -> str:
    payload = path.read_bytes()
    if path.suffix == ".json":
        payload = payload.replace(b"\r\n", b"\n")
        if not isinstance(json.loads(payload), dict):
            raise ValueError("JSON phải chứa một object")
    elif not payload.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("không đọc được chữ ký PNG")
    return hashlib.sha256(payload).hexdigest()


def cmd_all(args) -> int:
    RES.mkdir(exist_ok=True)
    status_path = RES / "run_status.json"
    status = dict.fromkeys(PIPELINE_CPS, "pending")
    summary = {"mshv": read_mshv(), "status": status, "starter_sha256": starter_hashes()}
    status_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    import numpy as np
    from lib import plots
    from lib.io import load_pack, write_json
    from lib.model import train_detector_head
    from starter import audit, curation, label_trust, mixing, sim_adapt

    pack = load_pack(Path(args.data) if args.data else MY_DATA)
    summary["data"] = str(pack.path.relative_to(LAB)) if pack.path.is_relative_to(LAB) else str(pack.path)
    summary["mshv"] = pack.meta.get("mshv")

    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    lv = R["leaky_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    state: dict = {}

    def cp1():
        m_honest = train_detector_head(X_tr, y_tr)
        m_leaky = train_detector_head(R["emb"][~lv], R["label"][~lv])
        sm_h = audit.slice_metrics(y_va, m_honest.predict_proba(X_va), sl_va)
        sm_l = audit.slice_metrics(R["label"][lv], m_leaky.predict_proba(R["emb"][lv]), R["slice_id"][lv])
        leak_honest = audit.check_scene_leakage(R["scene_id"][~hv], R["scene_id"][hv])
        leak_bad = audit.check_scene_leakage(R["scene_id"][~lv], R["scene_id"][lv])
        custom_val = audit.group_scene_split(R["scene_id"], val_ratio=0.25, seed=42)
        leak_custom = audit.check_scene_leakage(R["scene_id"][~custom_val], R["scene_id"][custom_val])
        gap_nr = audit.optimism_gap(
            sm_h["per_slice"]["night_rain"]["recall"],
            sm_l["per_slice"]["night_rain"]["recall"],
        )
        state["sm_honest"] = sm_h
        write_json(RES / "cp1_audit.json", {
            "honest_split_metrics": sm_h,
            "leaky_split_metrics": sm_l,
            "night_rain_optimism_gap": gap_nr,
            "honest_leakage_check": leak_honest,
            "leaky_leakage_check": leak_bad,
            "group_scene_split_check": leak_custom,
        })
        plots.plot_slice_diagnosis(sm_h, sm_l, RES / "fig_cp1_slices.png")

    def cp2():
        keep_mask, report = label_trust.filter_label_trust(G)
        audit_q = label_trust.audit_filter_quality(keep_mask, G["audit_mask"], G["audit_is_clean"])
        state["trust_keep"] = keep_mask
        state["trust_report"] = report
        write_json(RES / "cp2_label_trust.json", {
            "filter_report": report,
            "human_audit_quality": audit_q,
        })

    def cp3():
        trust_keep = state.get("trust_keep")
        if trust_keep is None:
            trust_keep, _ = label_trust.filter_label_trust(G)
            state["trust_keep"] = trust_keep
        final_keep, dedup_stats = curation.dedup_and_decontaminate(G["emb"], trust_keep, X_va)
        state["gen_curated_keep"] = final_keep

        # Chọn tập con giàu thông tin nhất dưới ngân sách 140 mẫu bằng độ bất định của v1
        m_v1 = train_detector_head(X_tr, y_tr)
        v1_gen_probs = m_v1.predict_proba(G["emb"])
        budget_keep = curation.select_informative_budget(G["label"], v1_gen_probs, final_keep, budget_k=140, min_class_ratio=0.40)
        state["gen_budget_keep"] = budget_keep

        # So sánh ESS khi lặp lại mẫu đêm mưa thật ×15 lần so với mẫu mới độc lập
        tr_slices = R["slice_id"][~hv]
        w_oversample = np.where(tr_slices == 3, 15.0, 1.0)
        ess_over = curation.effective_sample_size(w_oversample)
        n_nominal = float(np.sum(w_oversample))
        ess_fresh = curation.effective_sample_size(np.ones(int(round(n_nominal))))

        tr_rep = state.get("trust_report") or label_trust.filter_label_trust(G)[1]
        funnel = {
            "raw_total": tr_rep["total"],
            "after_label_trust": tr_rep["kept"],
            "after_dedup_decontam": dedup_stats["kept_final"],
            "after_informative_budget": int(np.sum(budget_keep)),
            "dropped_missing": tr_rep["dropped_missing"],
            "dropped_low_iou": tr_rep["dropped_low_iou"],
            "dropped_ghost": tr_rep["dropped_ghost"],
            "dropped_dup_or_leak": dedup_stats["dropped_val_leak"] + dedup_stats["dropped_duplicate"],
        }
        write_json(RES / "cp3_curation.json", {
            "dedup_decontamination": dedup_stats,
            "informative_budget_selected": int(np.sum(budget_keep)),
            "oversample_15x_nominal_samples": n_nominal,
            "oversample_15x_ess": ess_over,
            "fresh_equal_count_ess": ess_fresh,
            "funnel": funnel,
        })
        plots.plot_curation_funnel(funnel, RES / "fig_cp3_funnel.png")

    def cp4():
        clean_sim_X, clean_sim_y, san_stats = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
        gap_stats = sim_adapt.estimate_real_gap(clean_sim_X, R["unlabeled_night_rain_emb"])
        sim_targeted = sim_adapt.apply_targeted_dr(clean_sim_X, gap_stats, seed=12)
        wide_stats = {**gap_stats, "dropout_p": 0.78}
        sim_wide = sim_adapt.apply_targeted_dr(clean_sim_X, wide_stats, seed=12, jitter_range=3.4)
        state["sim_targeted"] = sim_targeted
        state["sim_clean_y"] = clean_sim_y

        def _eval_sim_variant(sX, sy):
            if sX is None:
                mh = train_detector_head(X_tr, y_tr)
            else:
                n_r = float(len(y_tr))
                w = np.concatenate([np.full(len(y_tr), 0.70), np.full(len(sy), 0.30 * n_r / len(sy))])
                mh = train_detector_head(np.vstack([X_tr, sX]), np.concatenate([y_tr, sy]), w)
            sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
            return {
                "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
                "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
                "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
                "macro_recall": sm["macro_recall"],
            }

        ablation = {
            "real_only": _eval_sim_variant(None, None),
            "raw_sim": _eval_sim_variant(clean_sim_X, clean_sim_y),
            "wide_dr": _eval_sim_variant(sim_wide, clean_sim_y),
            "targeted_dr": _eval_sim_variant(sim_targeted, clean_sim_y),
        }
        write_json(RES / "cp4_sim_adapt.json", {
            "sim_sanitization": san_stats,
            "gap_stats_summary": {
                "dropout_p": gap_stats["dropout_p"],
                "mean_l2_gap": gap_stats["mean_l2_gap"],
            },
            "ablation": ablation,
        })
        plots.plot_sim_adaptation(ablation, RES / "fig_cp4_sim_dr.png")

    def cp5():
        gen_keep = state.get("gen_curated_keep")
        if gen_keep is None:
            tk, _ = label_trust.filter_label_trust(G)
            gen_keep, _ = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
        sim_dr = state.get("sim_targeted")
        sim_clean_y = state.get("sim_clean_y")
        if sim_dr is None or sim_clean_y is None:
            csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
            gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
            sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
            sim_clean_y = csy

        cur_X = np.vstack([G["emb"][gen_keep], sim_dr])
        cur_y = np.concatenate([G["label"][gen_keep], sim_clean_y])

        # Tập test bị bẫy (trộn 80% mẫu sinh + 20% mẫu thật) để minh hoạ Slide 81
        synth_trap_X = np.vstack([cur_X[:240], X_va[:60]])
        synth_trap_y = np.concatenate([cur_y[:240], y_va[:60]])

        sweep = []
        heads = {}
        for a in ALPHAS:
            Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
            mh = train_detector_head(Xm, ym, wm)
            heads[a] = mh
            probs_va = mh.predict_proba(X_va)
            sm = audit.slice_metrics(y_va, probs_va, sl_va)
            trap_pred = mh.predict(synth_trap_X)
            trap_rec = float(np.sum((synth_trap_y == 1) & (trap_pred == 1)) / max(1, np.sum(synth_trap_y == 1)))
            sweep.append({
                "alpha": a,
                "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
                "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
                "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
                "day_occluded_recall": sm["per_slice"]["day_occluded"]["recall"],
                "macro_recall": sm["macro_recall"],
                "ece": mixing.expected_calibration_error(y_va, probs_va),
                "corrupted_synth_test_recall": trap_rec,
            })

        # Đối chứng: trộn bừa gen_pool + sim_pool sạch glitch (chưa lọc nhãn / chưa DR) ở alpha = 0.30
        csX_raw, csy_raw, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
        raw_X = np.vstack([G["emb"], csX_raw])
        raw_y = np.concatenate([G["label"], csy_raw])
        X_raw_m, y_raw_m, w_raw_m = mixing.make_same_budget_mix(X_tr, y_tr, raw_X, raw_y, 0.30)
        m_raw = train_detector_head(X_raw_m, y_raw_m, w_raw_m)
        sm_raw = audit.slice_metrics(y_va, m_raw.predict_proba(X_va), sl_va)

        # Đối chứng: lặp lại mẫu đêm mưa thật ×15 lần (cùng ngân sách tổng trọng số = len(y_tr))
        w_ov = np.where(R["slice_id"][~hv] == 3, 15.0, 1.0)
        w_ov = w_ov * (len(y_tr) / np.sum(w_ov))
        m_ov = train_detector_head(X_tr, y_tr, w_ov)
        sm_ov = audit.slice_metrics(y_va, m_ov.predict_proba(X_va), sl_va)

        choice = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
        best_a = choice["selected_alpha"]
        best_head = heads[best_a]
        best_probs = best_head.predict_proba(X_va)
        cal_th = mixing.calibrate_decision_threshold(y_va, best_probs, sl_va, max_day_fpr=0.05)
        best_sm = audit.slice_metrics(y_va, best_probs, sl_va, threshold=cal_th["threshold"])
        best_ece = mixing.expected_calibration_error(y_va, best_probs)

        write_json(RES / "cp5_mixing.json", {
            "max_day_drop": MAX_DAY_DROP,
            "sweep": sweep,
            "selection": choice,
            "calibrated_threshold": cal_th,
            "selected_ece": best_ece,
            "baselines_same_budget": {
                "real_oversample_15x": {
                    "night_rain_recall": sm_ov["per_slice"]["night_rain"]["recall"],
                    "day_clear_f1": sm_ov["per_slice"]["day_clear"]["f1"],
                },
                "unfiltered_raw_synth_alpha_0.30": {
                    "night_rain_recall": sm_raw["per_slice"]["night_rain"]["recall"],
                    "day_clear_f1": sm_raw["per_slice"]["day_clear"]["f1"],
                },
            },
        })
        write_json(RES / "candidate_v2.json", {
            "model_id": "det-v2-curated-synth",
            "mshv": pack.meta.get("mshv"),
            "selected_alpha": best_a,
            "calibrated_threshold": cal_th["threshold"],
            "ece": best_ece,
            "curated_gen_samples": int(np.sum(gen_keep)),
            "adapted_sim_samples": int(len(sim_dr)),
            "val_per_slice": best_sm["per_slice"],
            "weights": best_head.w,
            "bias": best_head.b,
            "handoff_note": "Ứng viên det-v2 bàn giao sang Lab Day 28 (Buổi 13) để kiểm thử vòng kín & cổng phát hành.",
        })
        plots.plot_mixing_curve(sweep, best_a, MAX_DAY_DROP, RES / "fig_cp5_mixing.png")

    for name, fn in (("CP1", cp1), ("CP2", cp2), ("CP3", cp3), ("CP4", cp4), ("CP5", cp5)):
        step(name, fn, status)

    complete = all(v == "ok" for v in status.values())
    if complete:
        digests = {}
        for name in EVIDENCE_FILES:
            try:
                digests[name] = evidence_hash(RES / name)
            except (OSError, ValueError) as exc:
                complete = False
                print(f"LỖI      results/{name}: {exc}")
        if complete:
            summary["evidence_sha256"] = digests
    write_json(status_path, summary)
    return 0 if complete else 1


def cmd_init_report(args) -> int:
    SUB.mkdir(exist_ok=True)
    for src, dst in (("REPORT_TEMPLATE.md", "REPORT.md"), ("REFLECTION_TEMPLATE.md", "REFLECTION.md")):
        d = SUB / dst
        if d.exists() and not args.force:
            print(f"Đã có submission/{dst} (giữ nguyên; dùng --force để ghi đè)")
            continue
        shutil.copyfile(LAB / src, d)
        print(f"Đã tạo submission/{dst}")
    return 0


def frozen_bad() -> list[str]:
    bad = []
    for line in (LAB / "FROZEN.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            p = LAB / rel.strip()
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                bad.append(rel.strip())
    return bad


def cmd_submit_check(args) -> int:
    problems = []
    if not valid_mshv(read_mshv()):
        problems.append("MSHV.txt trống hoặc sai định dạng")
    problems += [f"tệp frozen bị sửa: {p}" for p in frozen_bad()]
    problems += [f"thiếu results/{name}: chạy python run.py all"
                 for name in (*EVIDENCE_FILES, "run_status.json") if not (RES / name).is_file()]
    status_path = RES / "run_status.json"
    if status_path.is_file():
        try:
            st = json.loads(status_path.read_text(encoding="utf-8"))
            statuses = st["status"]
            if not isinstance(statuses, dict):
                raise ValueError("status phải là object")
        except (OSError, ValueError, KeyError, TypeError):
            problems.append("không đọc được results/run_status.json: chạy lại python run.py all")
        else:
            if st.get("mshv") != read_mshv():
                problems.append("results/ được sinh từ dữ liệu của MSHV khác: chạy lại gen-data và all")
            incomplete = [cp for cp in PIPELINE_CPS if statuses.get(cp) != "ok"]
            if incomplete:
                problems.append(f"lượt chạy gần nhất chưa hoàn tất {', '.join(incomplete)}: chạy lại python run.py all")
            if st.get("starter_sha256") != starter_hashes():
                problems.append("mã starter/ đã đổi sau lần chạy all: chạy lại python run.py all")
            if not incomplete:
                expected = st.get("evidence_sha256")
                if not isinstance(expected, dict):
                    problems.append("thiếu dấu vân tay kết quả: chạy lại python run.py all")
                else:
                    for name in EVIDENCE_FILES:
                        path = RES / name
                        if not path.is_file():
                            continue
                        try:
                            digest = evidence_hash(path)
                        except (OSError, ValueError) as exc:
                            problems.append(f"results/{name} bị hỏng ({exc}): chạy lại python run.py all")
                        else:
                            if digest != expected.get(name):
                                problems.append(f"results/{name} đã đổi sau lượt chạy: chạy lại python run.py all")
    for f in ("REPORT.md", "REFLECTION.md"):
        p = SUB / f
        if not p.is_file():
            problems.append(f"thiếu submission/{f}: chạy python run.py init-report")
            continue
        try:
            body = p.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeError):
            problems.append(f"không đọc được submission/{f}: lưu tệp ở định dạng UTF-8")
            continue
        if not body.strip():
            problems.append(f"submission/{f} còn trống")
        else:
            n = body.count("_(điền)_")
            if n:
                problems.append(f"submission/{f} còn {n} ô _(điền)_")
    for p in list(SUB.rglob("*")) + list(RES.glob("*.json")) + [LAB / "MSHV.txt"]:
        if p.is_file() and p.suffix in (".md", ".json", ".txt") and SECRET.search(
            p.read_text(encoding="utf-8", errors="ignore")
        ):
            problems.append(f"có chuỗi giống khoá bí mật (API key, token) trong {p.relative_to(LAB)}")
    for p in problems:
        print(f"CHƯA ĐẠT {p}")
    if problems:
        return 1
    print("SẴN SÀNG NỘP (lệnh này chỉ kiểm tra hồ sơ, không chấm điểm)")
    return 0


def cmd_clean(args) -> int:
    for d in (".work", "runs", ".cache", ".pytest_cache"):
        shutil.rmtree(LAB / d, ignore_errors=True)
    for p in LAB.rglob("__pycache__"):
        if ".venv" not in p.parts:
            shutil.rmtree(p, ignore_errors=True)
    print("Đã xoá tệp tạm (giữ results/, submission/, data/my_data/)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="run.py", description="Lab t4d27: dữ liệu tổng hợp và Sim-to-Real cho ca hiếm")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("gen-data")
    p.add_argument("--mshv")
    p = sub.add_parser("check")
    p.add_argument("cp")
    sub.add_parser("test")
    p = sub.add_parser("all")
    p.add_argument("--data", help="thư mục dữ liệu khác data/my_data (ví dụ tests/fixtures/P1)")
    p = sub.add_parser("hint")
    p.add_argument("cp")
    p = sub.add_parser("init-report")
    p.add_argument("--force", action="store_true")
    sub.add_parser("submit-check")
    sub.add_parser("clean")
    args = ap.parse_args(argv)
    fn = {
        "preflight": cmd_preflight,
        "gen-data": cmd_gen_data,
        "check": cmd_check,
        "test": cmd_test,
        "all": cmd_all,
        "hint": cmd_hint,
        "init-report": cmd_init_report,
        "submit-check": cmd_submit_check,
        "clean": cmd_clean,
    }[args.cmd]
    return fn(args)


if __name__ == "__main__":
    sys.exit(main())
