"""Fixture dùng chung cho toàn bộ test."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import pipeline  # noqa: E402


@pytest.fixture(scope="session")
def demo_video(tmp_path_factory) -> Path:
    """Video mẫu 60 s (highlight thật ở 15–21 s, 40–46 s) kèm ground_truth.json, tạo một lần cho cả phiên test.
    sample_data/ không có trên Git nên test không dựa vào file có sẵn ở đó."""
    from src.synthetic import make_demo
    return make_demo(tmp_path_factory.mktemp("demo") / "synthetic_demo.mp4")


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path, monkeypatch):
    """Mỗi test dùng cache riêng: không đọc lại kết quả cũ trong .cache/ nên lỗi mới không bị che."""
    monkeypatch.setattr(pipeline, "CACHE_DIR", tmp_path / "analysis_cache")


# ---------------------------------------------------------------- web
def page_text(app) -> str:
    """Toàn bộ HTML mà app.py tự dựng (st.html) trên trang đang mở của AppTest."""
    return "\n".join(e.proto.body for e in app.get("html"))


def press(app, label: str):
    """Bấm nút đầu tiên có nhãn chứa `label`."""
    return next(b for b in app.button if label in b.label).click().run()


def keep_slider(app):
    return next(s for s in app.sidebar.slider if s.label == "Thời lượng giữ lại")


def video_box(app):
    return next(s for s in app.sidebar.selectbox if s.label == "Video")


def duration_shown(app) -> str:
    """Thời lượng video ở dòng thông tin trên thanh bên."""
    return re.search(r'class="meta">.*?<code>([\d:]+)</code>', page_text(app)).group(1)
