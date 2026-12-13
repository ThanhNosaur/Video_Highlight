"""Fixture dùng chung cho toàn bộ test."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import pipeline  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Mỗi test dùng cache riêng: không đọc lại kết quả cũ trong .cache/ nên lỗi mới không bị che."""
    monkeypatch.setattr(pipeline, "CACHE_DIR", tmp_path / "analysis_cache")
