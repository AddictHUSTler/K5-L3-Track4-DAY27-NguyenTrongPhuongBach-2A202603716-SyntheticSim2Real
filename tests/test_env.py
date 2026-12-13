"""Kiểm tra môi trường và tính toàn vẹn của hai bộ fixture công khai P1, P2."""
from __future__ import annotations

from pathlib import Path
import sys
import matplotlib
import numpy as np
import pytest

from lib.io import check_hashes

LAB_DIR = Path(__file__).resolve().parents[1]


def test_python_and_packages():
    assert (3, 11) <= sys.version_info[:2] < (3, 14)
    assert np.__version__.startswith("2.")
    assert matplotlib.__version__.startswith("3.")
    assert pytest.__version__.startswith("8.")


def test_public_fixtures_intact():
    for name in ("P1", "P2"):
        p = LAB_DIR / "tests" / "fixtures" / name
        assert (p / "meta.json").is_file(), f"Thiếu fixture {name}"
        assert check_hashes(p) == [], f"Hash fixture {name} bị lệch"
