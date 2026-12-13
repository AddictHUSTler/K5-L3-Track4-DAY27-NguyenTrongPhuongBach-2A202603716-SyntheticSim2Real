"""Kiểm thử hồi quy cho CLI run.py và evaluate.py (độc lập với TODO của học viên)."""
from __future__ import annotations

from argparse import Namespace
import base64
import hashlib
import json
from types import SimpleNamespace
import pytest

import evaluate
import run


def test_cp0_requires_all_five_predictions(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "SUB", tmp_path)
    monkeypatch.setattr(run, "cmd_preflight", lambda args: 0)
    report = tmp_path / "REPORT.md"
    report.write_text("## 2. Kiểm toán\nChưa có bảng dự đoán.\n", encoding="utf-8")
    assert run.cmd_check(Namespace(cp="CP0")) == 1

    rows = [f"| {i} | Câu hỏi | Dự đoán {i} |" for i in range(1, 6)]
    header = "## 1. Dự đoán\n\n| # | Câu hỏi | Dự đoán |\n|---|---|---|\n"
    report.write_text(header + "\n".join(rows[:-1]), encoding="utf-8")
    assert run.cmd_check(Namespace(cp="CP0")) == 1
    report.write_text(header + "\n".join(rows), encoding="utf-8")
    assert run.cmd_check(Namespace(cp="CP0")) == 0


@pytest.fixture
def completed_submission(tmp_path, monkeypatch):
    results = tmp_path / "results"
    reports = tmp_path / "submission"
    for folder in (results, reports, tmp_path / "starter"):
        folder.mkdir()
    monkeypatch.setattr(run, "LAB", tmp_path)
    monkeypatch.setattr(run, "RES", results)
    monkeypatch.setattr(run, "SUB", reports)
    for file in ("FROZEN.sha256", "starter/__init__.py"):
        (tmp_path / file).touch()
    (tmp_path / "MSHV.txt").write_text("V2024999\n", encoding="utf-8")
    for file in ("REPORT.md", "REFLECTION.md"):
        (reports / file).write_text("# Báo cáo đã điền\n", encoding="utf-8")
    pixel = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jJ20AAAAASUVORK5CYII="
    )
    for name in run.EVIDENCE_FILES:
        if name.endswith(".json"):
            (results / name).write_text("{}", encoding="utf-8")
        else:
            (results / name).write_bytes(pixel)
    sha = hashlib.sha256(b"").hexdigest()
    status = {
        "mshv": "V2024999",
        "status": {f"CP{i}": "ok" for i in range(1, 6)},
        "starter_sha256": {"__init__.py": sha},
        "evidence_sha256": {name: run.evidence_hash(results / name) for name in run.EVIDENCE_FILES},
    }
    status_path = results / "run_status.json"
    status_path.write_text(json.dumps(status), encoding="utf-8")
    return results, status_path, status


def test_submit_check_detects_missing_or_tampered_evidence(completed_submission):
    results, _, _ = completed_submission
    assert run.cmd_submit_check(Namespace()) == 0
    (results / "candidate_v2.json").write_text('{"tampered": true}', encoding="utf-8")
    assert run.cmd_submit_check(Namespace()) == 1


def test_submit_check_rejects_unfilled_placeholder(completed_submission):
    assert run.cmd_submit_check(Namespace()) == 0
    (run.SUB / "REPORT.md").write_text("Kết luận: _(điền)_\n", encoding="utf-8")
    assert run.cmd_submit_check(Namespace()) == 1


@pytest.mark.parametrize(("boom", "expected_status", "exit_code"), [(False, "fail", 0), (True, "error", 1)])
def test_evaluate_distinguishes_wrong_value_and_exception(tmp_path, monkeypatch, boom, expected_status, exit_code):
    (tmp_path / "starter").mkdir()
    out = tmp_path / "score.json"

    def bad_gap(a, b):
        if boom:
            raise RuntimeError("crash")
        return -999.0

    monkeypatch.setattr(evaluate, "public_datasets", lambda: [])
    monkeypatch.setattr(evaluate, "CRITERIA", [("R6.B1", "R6", 2.0)])
    monkeypatch.setattr(evaluate, "eval_datasets", lambda *a, **k: None)
    monkeypatch.setattr(evaluate, "load_starter", lambda p: {
        "audit": SimpleNamespace(optimism_gap=bad_gap),
        "label_trust": Exception("skip"),
        "curation": Exception("skip"),
        "sim_adapt": Exception("skip"),
        "mixing": Exception("skip"),
    })
    assert evaluate.main(["--submission", str(tmp_path), "--out", str(out)]) == exit_code
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["checks"][0]["status"] == expected_status
