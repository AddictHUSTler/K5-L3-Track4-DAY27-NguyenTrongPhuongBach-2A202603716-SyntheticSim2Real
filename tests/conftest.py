"""Cấu hình pytest cho lab t4d27: chặn kết nối mạng, xoá biến môi trường khoá API, nạp fixture công khai."""
from __future__ import annotations

import os
from pathlib import Path
import socket
import pytest

from lib.io import load_pack

LAB_DIR = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _offline_and_no_keys(monkeypatch):
    for k in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "LLM_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    def _blocked(*args, **kwargs):
        raise RuntimeError("Test của lab chạy hoàn toàn offline, không được mở kết nối mạng.")

    monkeypatch.setattr(socket, "create_connection", _blocked)


@pytest.fixture(scope="session")
def p1_pack():
    return load_pack(LAB_DIR / "tests" / "fixtures" / "P1")


@pytest.fixture(scope="session")
def p2_pack():
    return load_pack(LAB_DIR / "tests" / "fixtures" / "P2")
