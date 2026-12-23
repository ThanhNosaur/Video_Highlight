"""Test Web Demo theo bộ Olympic Highlights: danh sách video có nhãn, điểm F1/AP, so sánh phương pháp."""
from __future__ import annotations

import shutil

import pytest
from streamlit.testing.v1 import AppTest

from src.pipeline import ROOT
from src.utils import run_cmd

def make_app(tmp_path, demo, olympic: bool = True, sample=None) -> AppTest:
    """Bản sao app.py trong thư mục tạm, kèm bộ Olympic giả gồm 1 video test (London 2017) có nhãn.
    `demo`: video mẫu 60 s (highlight thật ở 15–21 s, 40–46 s); `sample`: video đặt vào sample_data/ (mặc định demo)."""
    shutil.copy(ROOT / "app.py", tmp_path / "app.py")
    (tmp_path / "sample_data").mkdir()
    for v in (demo,) if sample is None else sample:
        shutil.copy(v, tmp_path / "sample_data")
    if olympic:
        root = tmp_path / "data" / "olympic_highlights"
        (root / "Long Jump").mkdir(parents=True)
        (root / "videos").mkdir()
        shutil.copy(demo, root / "videos" / "long_jump_9.mp4")
        rows = [("Not a highlight", 0, 374), ("Highlight", 375, 524), ("Not a highlight", 525, 999),
                ("Highlight", 1000, 1149), ("Not a highlight", 1150, 1499)]
        (root / "Long Jump" / "long_jump_9.csv").write_text(
            "Event type,First frame,Last frame,Num. frames,Identity\n"
            + "".join(f"{t},{a},{b},{b - a + 1},X\n" for t, a, b in rows), encoding="utf-8")
        (root / "videos.csv").write_text(
            "sport,ground_truth_file,url,competition,fps,frames,duration_s\n"
            "Long Jump,long_jump_9.csv,https://x,World Championships London 2017,25,1500,60.0\n", encoding="utf-8")
    return AppTest.from_file(str(tmp_path / "app.py"), default_timeout=180)


def test_labelled_video_shows_scores_and_comparison(tmp_path, demo_video):
    app = make_app(tmp_path, demo_video).run()
    assert not app.exception
    video = next(s for s in app.sidebar.selectbox if s.label == "Video")
    assert "TEST" in video.format_func(video.value)
    next(b for b in app.button if "Phân tích" in b.label).click().run()
    assert {"F1 theo frame", "F1 theo lượt thi", "AP"} <= {m.label for m in app.metric}
    assert any("So sánh phương pháp" in t.label for t in app.tabs)
    assert any("So với nhãn" in t.label for t in app.tabs)
    hit = next(m for m in app.metric if m.label == "Lượt thi được chọn trúng")
    assert hit.value.endswith("/2")                     # 2 lượt thi trong nhãn giả
    assert any("Mô hình AI" in str(df.value) or "Chỉ hình ảnh" in str(df.value) for df in app.dataframe)


def test_app_without_olympic_data_still_lists_sample_videos(tmp_path, demo_video):
    app = make_app(tmp_path, demo_video, olympic=False).run()
    assert not app.exception
    source = next(r for r in app.sidebar.radio if r.label == "Nguồn video")
    assert "Bộ Olympic Highlights" not in source.options
    assert "F1 theo frame" not in {m.label for m in app.metric}


@pytest.fixture
def silent_video(tmp_path):
    path = tmp_path / "silent.mp4"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=10", str(path)])
    return path


def test_audio_only_on_silent_video_warns(tmp_path, demo_video, silent_video):
    app = make_app(tmp_path, demo_video, olympic=False, sample=(silent_video,))
    app.query_params["video"] = "sample_data/silent.mp4"
    app.run()
    next(r for r in app.sidebar.radio if r.label == "Cách chấm điểm S(t)").set_value("Chỉ âm thanh").run()
    assert not app.exception
    assert any("không có âm thanh" in w.value for w in app.warning)


def test_picking_olympic_video_after_link_keeps_the_choice(tmp_path, demo_video, silent_video):
    app = make_app(tmp_path, demo_video)                                                  # long_jump_9: 60 s
    root = tmp_path / "data" / "olympic_highlights"
    for vid, seconds in (("long_jump_7", 5), ("long_jump_8", 10)):
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(silent_video), "-t", str(seconds), "-c", "copy",
                 str(root / "videos" / f"{vid}.mp4")])
        (root / "Long Jump" / f"{vid}.csv").write_text(
            "Event type,First frame,Last frame,Num. frames,Identity\nHighlight,0,99,100,X\n", encoding="utf-8")
        with open(root / "videos.csv", "a", encoding="utf-8") as f:
            f.write(f"Long Jump,{vid}.csv,https://x,World Championships London 2017,25,100,{seconds}.0\n")
    app.query_params["video"] = "data/olympic_highlights/videos/long_jump_9.mp4"    # cuối danh sách
    app.run()
    assert next(m for m in app.metric if m.label == "Thời lượng").value == "01:00.0"
    video = next(s for s in app.sidebar.selectbox if s.label == "Video")
    video.select_index(next(i for i, k in enumerate(video.options) if "long_jump_8" in k)).run()
    assert not app.exception
    assert next(m for m in app.metric if m.label == "Thời lượng").value == "00:10.0"


def test_demo_video_is_selected_by_default(tmp_path, demo_video, silent_video):
    """Mở web là thấy sẵn javelin_2 (video dùng để demo), dù high_jump_2 đứng trước trong danh sách."""
    app = make_app(tmp_path, demo_video)
    root = tmp_path / "data" / "olympic_highlights"
    for sport, vid in (("High Jump", "high_jump_2"), ("Javelin", "javelin_2")):
        (root / sport).mkdir()
        shutil.copy(silent_video, root / "videos" / f"{vid}.mp4")
        (root / sport / f"{vid}.csv").write_text(
            "Event type,First frame,Last frame,Num. frames,Identity\nHighlight,0,99,100,X\n", encoding="utf-8")
        with open(root / "videos.csv", "a", encoding="utf-8") as f:
            f.write(f"{sport},{vid}.csv,https://x,World Championships London 2017,25,250,10.0\n")
    app.run()
    assert not app.exception
    video = next(s for s in app.sidebar.selectbox if s.label == "Video")
    assert "high_jump_2" in video.options[0]
    assert "javelin_2" in video.value
