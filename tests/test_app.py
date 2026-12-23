"""Test Web Demo theo bộ Olympic Highlights: danh sách video có nhãn, điểm F1/AP, so sánh phương pháp."""
from __future__ import annotations

import re
import shutil

import pytest
from streamlit.testing.v1 import AppTest

from conftest import duration_shown, page_text, press, video_box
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
    assert "Tập kiểm tra" in page_text(app)
    press(app, "Phân tích video")
    assert [t.label for t in app.tabs] == ["Xem trước", "Đối chiếu lượt thi", "So sánh cách chọn", "Hình ảnh và âm thanh"]
    assert re.search(r"Khớp \d trong 2 lượt thi", page_text(app))       # 2 lượt thi trong nhãn giả
    press(app, "Xem đối chiếu")
    assert not app.exception
    assert re.search(r"\d trong 2 lượt thi được chọn đúng", page_text(app))
    app.session_state["tab"] = "So sánh cách chọn"
    app.run()
    assert not app.exception
    table = page_text(app)
    assert all(name in table for name in ("F1 theo lượt thi", "F1 theo khung hình", "AP", "Chỉ hình ảnh", "Chỉ âm thanh",
                                          "Ngẫu nhiên"))
    app.session_state["tab"] = "Hình ảnh và âm thanh"
    app.session_state["open_mel"] = app.session_state["open_features"] = True
    app.run()
    assert not app.exception
    assert "mốc cắt cảnh" in page_text(app)


def test_export_then_review_and_change_video(tmp_path, demo_video):
    app = make_app(tmp_path, demo_video).run()
    press(app, "Phân tích video")
    press(app, "Ghép")
    assert not app.exception
    assert "Tải bản highlight" in page_text(app) and len(app.get("download_button")) == 1
    press(app, "Đối chiếu với 2 lượt thi")
    assert "được chọn đúng" in page_text(app)
    press(app, "Đổi video")
    assert "Thông tin video" in page_text(app)
    press(app, "Đổi video")                              # ở màn hình chọn video: chuyển sang tải lên
    assert len(app.file_uploader) == 1
    press(app, "Mở synthetic_demo.mp4")
    assert not app.exception
    assert video_box(app).value.endswith("synthetic_demo.mp4")


def test_custom_cut_applies_only_on_confirm(tmp_path, demo_video):
    app = make_app(tmp_path, demo_video).run()
    press(app, "Phân tích video")
    press(app, "Tùy chỉnh cách cắt")
    assert not app.exception
    app.slider(key="cut_sigma_s").set_value(3.0).run()
    assert app.session_state["cut_values"]["sigma_s"] == 1.5
    press(app, "Tùy chỉnh cách cắt")
    app.slider(key="cut_sigma_s").set_value(3.0)
    press(app, "Áp dụng")
    assert not app.exception
    assert app.session_state["cut_values"]["sigma_s"] == 3.0
    press(app, "Tùy chỉnh cách cắt")
    press(app, "Đặt lại")
    assert app.session_state["cut_values"]["sigma_s"] == 1.5


def test_app_without_olympic_data_still_lists_sample_videos(tmp_path, demo_video):
    app = make_app(tmp_path, demo_video, olympic=False).run()
    assert not app.exception
    source = next(r for r in app.sidebar.selectbox if r.label == "Nguồn video")
    assert "Olympic Highlights" not in source.options
    source.set_value("Video có sẵn").run()
    press(app, "Phân tích video")
    assert not app.exception
    assert [t.label for t in app.tabs] == ["Xem trước", "Hình ảnh và âm thanh"]      # không có nhãn thì không đối chiếu


@pytest.fixture
def silent_video(tmp_path):
    path = tmp_path / "silent.mp4"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x240:r=25:d=10", str(path)])
    return path


def test_audio_only_on_silent_video_warns(tmp_path, demo_video, silent_video):
    app = make_app(tmp_path, demo_video, olympic=False, sample=(silent_video,))
    app.query_params["video"] = "sample_data/silent.mp4"
    app.run()
    next(r for r in app.sidebar.radio if r.label == "Chọn đoạn dựa trên").set_value("Chỉ âm thanh").run()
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
    assert duration_shown(app) == "01:00"
    video = video_box(app)
    video.select_index(next(i for i, k in enumerate(video.options) if "long_jump_8" in k)).run()
    assert not app.exception
    assert duration_shown(app) == "00:10"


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
    video = video_box(app)
    assert "Nhảy cao" in video.options[0]
    assert "javelin_2" in video.value
