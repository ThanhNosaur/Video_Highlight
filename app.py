"""Web Demo – Tự động tạo video Highlight đa phương thức (CS232 – UIT).

Chạy:  streamlit run app.py
"""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.audio_analyzer import load_audio, mel_spectrogram_db  # noqa: E402
from src.fusion_cutter import cut_and_concat  # noqa: E402
from src.learned_fusion import build_features, load_model, predict_score  # noqa: E402
from src.pipeline import (PRESETS, HighlightParams, analyze, file_fingerprint, fused_score,  # noqa: E402
                          preset_params, select_highlights)
from src.utils import fmt_time, probe_video, smooth  # noqa: E402
from src.video_analyzer import extract_keyframe  # noqa: E402

C_AUDIO, C_VIDEO, C_FUSION, C_SEL = "#257de0", "#f47230", "#00b894", "rgba(0,184,148,0.16)"
UPLOAD_DIR = ROOT / ".cache" / "uploads"
OUT_DIR = ROOT / "outputs"
VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}

st.set_page_config(page_title="CS232 · Video Highlight AI", page_icon="🎬", layout="wide")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def list_local_videos() -> list[Path]:
    found = []
    for base in (ROOT / "sample_data", ROOT / "data"):
        if base.exists():
            found += [p for p in base.rglob("*") if p.suffix.lower() in VIDEO_EXT]
    return sorted(found, key=lambda p: (p.parent.name, p.name))


def save_upload(up) -> Path:
    """Lưu file tải lên theo hash nội dung, để hai file khác nhau nhưng trùng tên không bị nhầm lẫn."""
    saved = st.session_state.get("upload")
    if saved and saved[0] == up.file_id and saved[1].exists():      # rerun: không hash lại
        return saved[1]
    up.seek(0)
    digest = hashlib.file_digest(up, "sha1").hexdigest()[:16]
    dest = UPLOAD_DIR / digest / Path(up.name).name
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        up.seek(0)
        with open(tmp, "wb") as f:
            shutil.copyfileobj(up, f)
        os.replace(tmp, dest)
    st.session_state["upload"] = (up.file_id, dest)
    return dest


def drop_video_link():
    """Người dùng tự chọn video ở thanh bên -> bỏ ?video=... để lựa chọn mới có hiệu lực."""
    st.query_params.pop("video", None)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False, max_entries=4)
def get_mel(path: str, fingerprint: str):
    y = load_audio(path)
    if y.size == 0:
        return None
    return mel_spectrogram_db(y)


def run_analysis(path: str):
    fp = file_fingerprint(path)
    cached = st.session_state.get("analysis")
    if cached is not None and st.session_state.get("analysis_fp") == fp:
        return cached
    bar = st.progress(0.0, text="Đang phân tích…")
    t0 = time.perf_counter()
    analysis = analyze(path, progress=lambda f, msg: bar.progress(min(1.0, f), text=msg))
    el = time.perf_counter() - t0
    tm = f"audio {analysis.timings.get('audio_s', 0)}s · video {analysis.timings.get('video_s', 0)}s"
    bar.progress(1.0, text=(f"Phân tích xong trong {el:.1f}s ({tm})" if el > 1.0 else
                            f"Dùng lại kết quả phân tích đã lưu (lần đầu mất {tm})"))
    st.session_state.update(analysis=analysis, analysis_fp=fp, rendered=None)
    return analysis


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("🎬 Video Highlight AI")
st.sidebar.caption("CS232 – Tính toán Đa phương tiện · UIT")

src_mode = st.sidebar.radio("Nguồn video", ["Tải lên", "Có sẵn trong máy"], horizontal=True,
                            on_change=drop_video_link)
video_path: str | None = None
if src_mode == "Tải lên":
    up = st.sidebar.file_uploader("Chọn video (.mp4, .mkv, .mov…)", type=[e[1:] for e in VIDEO_EXT],
                                  on_change=drop_video_link)
    if up is not None:
        video_path = str(save_upload(up))
else:
    vids = list_local_videos()
    if vids:
        choice = st.sidebar.selectbox("Video", vids, format_func=lambda p: f"{p.parent.name}/{p.name}",
                                      on_change=drop_video_link)
        video_path = str(choice)
    else:
        st.sidebar.info("Chưa có video trong sample_data/ hoặc data/. "
                        "Chạy `python -m src.synthetic` để tạo video mẫu.")

# Link mở thẳng 1 video trong thư mục dự án (tiện khi demo): http://localhost:8501/?video=sample_data/synthetic_demo.mp4
auto_analyze = False
qp_video = st.query_params.get("video")
if qp_video:
    cand = (ROOT / qp_video).resolve()
    if cand.is_file() and ROOT in cand.parents and cand.suffix.lower() in VIDEO_EXT:
        video_path, auto_analyze = str(cand), True
        st.sidebar.caption(f"Đang mở từ link: `{qp_video}`")

st.sidebar.divider()
preset_key = st.sidebar.selectbox("Preset", list(PRESETS), format_func=lambda k: PRESETS[k]["label"], index=0)
base = preset_params(preset_key)
st.sidebar.caption(PRESETS[preset_key].get("note", ""))

model_bundle = get_model()
trained_on = (model_bundle or {}).get("meta", {}).get("trained_on", "nhãn của người")
scorer_opts = ["Late fusion (trọng số tay)"] + ([f"AI Learned Fusion (huấn luyện trên {trained_on})"] if model_bundle else [])
scorer = st.sidebar.radio("Cách chấm điểm S(t)", scorer_opts)
use_learned = scorer.startswith("AI")

key = f"_{preset_key}"   # đổi preset -> thanh trượt nhận giá trị mặc định mới
if not use_learned:
    w_audio = st.sidebar.slider("Trọng số Âm thanh w_a", 0.0, 1.0, float(base.w_audio), 0.05, key="wa" + key,
                                help="w_video = 1 − w_a")
else:
    w_audio = base.w_audio
    meta = model_bundle["meta"]
    if "cv_ap" in meta:
        st.sidebar.caption(f"Mô hình GBM · CV trên Olympic: AP = {meta['cv_ap']:.3f} ± {meta.get('cv_ap_std', 0):.3f}, "
                           f"F1 = {meta.get('cv_f1', 0):.3f} · Test London 2017: AP = {meta.get('test_ap', 0):.3f}")
mode = st.sidebar.radio("Chiến lược chọn đoạn", ["Theo đỉnh (pha bóng)", "Knapsack theo shot"], horizontal=False)
if mode.startswith("Theo đỉnh"):
    target = st.sidebar.slider("Thời lượng highlight mục tiêu (s)", 10, 300, int(base.target_duration), 5, key="tg" + key)
    c1, c2 = st.sidebar.columns(2)
    pre_pad = c1.number_input("Lùi trước đỉnh (s)", 0.0, 30.0, float(base.pre_pad), 0.5, key="pre" + key)
    post_pad = c2.number_input("Kéo sau đỉnh (s)", 0.0, 30.0, float(base.post_pad), 0.5, key="post" + key)
    min_dist = st.sidebar.slider("Khoảng cách tối thiểu giữa 2 pha (s)", 2, 60, int(base.min_peak_distance_s), 1,
                                 key="md" + key)
    min_score = st.sidebar.slider("Ngưỡng điểm tối thiểu", 0.0, 1.0, float(base.min_score), 0.05, key="ms" + key)
    budget = 0.15
else:
    budget = st.sidebar.slider("Tỷ lệ thời lượng giữ lại", 0.05, 0.5, 0.15, 0.01)
    target, pre_pad, post_pad, min_dist, min_score = base.target_duration, 0, 0, 1, 0
sigma = st.sidebar.slider("Làm mượt Gaussian σ (s)", 0.0, 5.0, float(base.sigma_s), 0.5)

params = HighlightParams(w_audio=w_audio, w_video=1 - w_audio, sigma_s=sigma, target_duration=target,
                         pre_pad=pre_pad, post_pad=post_pad, min_peak_distance_s=min_dist, min_score=min_score,
                         mode="peaks" if mode.startswith("Theo đỉnh") else "knapsack", budget_ratio=budget)

# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
st.title("Tự động tạo Video Highlight bằng Âm thanh + Hình ảnh")
st.caption("Nhánh Âm thanh: RMS · Spectral Flux · Tần số cao (STFT)  ⟶  "
           "Nhánh Video: Optical Flow · HSV Histogram Shot Detection  ⟶  Fusion S(t)  ⟶  FFmpeg")

if not video_path:
    st.info("⬅️ Chọn hoặc tải lên một video ở thanh bên để bắt đầu.")
    st.stop()

try:
    info = probe_video(video_path)
except (RuntimeError, ValueError) as e:
    st.error(f"Không đọc được video: {e}")
    st.stop()
m = st.columns(5)
m[0].metric("Thời lượng", fmt_time(info["duration"]))
m[1].metric("Độ phân giải", f"{info['width']}×{info['height']}")
m[2].metric("Frame rate", f"{info['fps']:.1f} fps")
m[3].metric("Âm thanh", (info["audio_codec"] or "—").upper() + (f" · {info['audio_sr']/1000:g} kHz" if info["audio_sr"] else ""))
m[4].metric("Dung lượng", f"{info['size_bytes'] / 1e6:.1f} MB")

fp = file_fingerprint(video_path)
if st.session_state.get("analysis_fp") != fp and not auto_analyze:
    with st.expander("Xem video gốc", expanded=False):
        st.video(video_path)
    if not st.button("🚀 Phân tích video", type="primary"):
        st.stop()
try:
    analysis = run_analysis(video_path)
except RuntimeError as e:
    st.error(f"Không đọc được video: {e}")
    st.stop()
if analysis.warning:
    st.warning(analysis.warning)
if not analysis.audio.get("has_audio", True):
    st.warning("Video không có âm thanh → chỉ dùng nhánh Hình ảnh.")

# ---- Điểm số & chọn đoạn (nhanh, chạy lại mỗi khi đổi thanh trượt) ----
n, hop = analysis.n_steps, analysis.hop_s
t = (np.arange(n) + 0.5) * hop
if use_learned:
    X = build_features(analysis.audio, analysis.video, hop)
    score = predict_score(model_bundle["model"], X, hop, sigma)
else:
    score = fused_score(analysis, params)
_, segments = select_highlights(analysis, params, score)
segments = sorted(segments, key=lambda s: s.start)
render_key = (fp, tuple((float(s.start), float(s.end)) for s in segments))   # video + các đoạn đang chọn
total = sum(s.duration for s in segments)

k = st.columns(4)
k[0].metric("Số pha highlight", len(segments))
k[1].metric("Tổng thời lượng", fmt_time(total))
k[2].metric("Tỷ lệ nén thời gian", f"×{analysis.duration / total:.1f}" if total else "—")
k[3].metric("Số lần chuyển cảnh", int(np.sum(analysis.video["cuts"])))

if not segments:
    st.info("Không tìm thấy đoạn highlight nào đạt điều kiện. Thử giảm ngưỡng điểm hoặc tăng thời lượng giữ lại.")

tab1, tab2, tab3, tab4 = st.tabs(["📈 Biểu đồ độ gay cấn", "🎬 Highlight", "🔬 Đặc trưng chi tiết", "ℹ️ Cách hoạt động"])

# ---------------------------------------------------------------- tab 1
with tab1:
    fig = go.Figure()
    for sg in segments:
        fig.add_vrect(x0=sg.start, x1=sg.end, fillcolor=C_SEL, line_width=0, layer="below")
    sig_steps = max(sigma, 0.5) / hop     # vẽ 2 nhánh đã làm mượt cùng σ để dễ so với S(t)
    if analysis.audio.get("has_audio", True):
        fig.add_trace(go.Scatter(x=t, y=smooth(analysis.audio["audio_score"][:n], sig_steps), name="S_audio (âm thanh)",
                                 line=dict(color=C_AUDIO, width=1.4), opacity=0.8, hovertemplate="%{y:.2f}"))
    fig.add_trace(go.Scatter(x=t, y=smooth(analysis.video["visual_score"][:n], sig_steps), name="S_visual (hình ảnh)",
                             line=dict(color=C_VIDEO, width=1.4), opacity=0.8, hovertemplate="%{y:.2f}"))
    fig.add_trace(go.Scatter(x=t, y=score, name="S(t) hợp nhất", line=dict(color=C_FUSION, width=2.5),
                             hovertemplate="%{y:.2f}"))
    for sg in segments:
        fig.add_annotation(x=sg.peak_time, y=sg.peak_score, text=f"#{sg.rank}", showarrow=False, yshift=10,
                           font=dict(size=11, color="#333"))
    fig.update_layout(height=420, hovermode="x unified", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.08, x=0), xaxis_title="Thời gian (s)",
                      yaxis_title="Điểm (0–1)", yaxis_range=[0, 1.08], plot_bgcolor="white")
    fig.update_xaxes(showgrid=True, gridcolor="#eee")
    fig.update_yaxes(showgrid=True, gridcolor="#eee")
    st.plotly_chart(fig, width="stretch")
    st.caption("Vùng tô xanh = đoạn được chọn vào highlight. Số #k = thứ hạng theo điểm đỉnh. "
               "S_audio/S_visual được làm mượt cùng σ để dễ so sánh; xem tín hiệu thô ở tab Đặc trưng chi tiết.")

# ---------------------------------------------------------------- tab 2
with tab2:
    df = pd.DataFrame([{
        "Hạng": s.rank, "Bắt đầu": fmt_time(s.start), "Kết thúc": fmt_time(s.end),
        "Thời lượng (s)": round(s.duration, 1), "Đỉnh lúc": fmt_time(s.peak_time),
        "Điểm đỉnh": round(s.peak_score, 3), "Điểm TB": round(s.mean_score, 3),
    } for s in segments])
    st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("Keyframe đại diện (frame giữa mỗi pha)")
    kf_dir = ROOT / ".cache" / "keyframes" / fp
    kf_dir.mkdir(parents=True, exist_ok=True)
    cols = st.columns(4)
    for i, sg in enumerate(segments[:16]):
        mid = (sg.start + sg.end) / 2
        img = kf_dir / f"{mid:.1f}.jpg"
        if not img.exists():
            try:
                extract_keyframe(video_path, mid, img)
            except Exception:  # noqa: BLE001
                continue
        cols[i % 4].image(str(img), caption=f"#{sg.rank} · {fmt_time(sg.start)}–{fmt_time(sg.end)}")

    st.subheader("Xuất video highlight")
    if st.button("✂️ Cắt & ghép bằng FFmpeg", type="primary", disabled=not segments):
        OUT_DIR.mkdir(exist_ok=True)
        out = OUT_DIR / f"{Path(video_path).stem}_highlight.mp4"
        with st.spinner(f"Đang encode {len(segments)} đoạn (H.264 + AAC, fade 0.4 s)…"):
            t0 = time.perf_counter()
            cut_and_concat(video_path, segments, out)
            st.session_state["rendered"] = (str(out), time.perf_counter() - t0, render_key)
    rendered = st.session_state.get("rendered")
    if rendered and rendered[2] != render_key:
        st.info("Các đoạn được chọn đã thay đổi so với video đã xuất. Bấm **Cắt & ghép** để xuất lại.")
    elif rendered and Path(rendered[0]).exists():
        out, el, _ = rendered
        oi = probe_video(out)
        st.success(f"Xong trong {el:.1f}s · {fmt_time(oi['duration'])} · {oi['size_bytes']/1e6:.1f} MB "
                   f"(gốc {info['size_bytes']/1e6:.1f} MB)")
        st.video(out)
        with open(out, "rb") as f:
            st.download_button("⬇️ Tải highlight .mp4", f, file_name=Path(out).name, mime="video/mp4")

# ---------------------------------------------------------------- tab 3
with tab3:
    a, v = analysis.audio, analysis.video
    rows = [("Âm lượng RMS (dB)", a["loudness_db"], C_AUDIO), ("Spectral Flux", a["flux"], C_AUDIO),
            ("Năng lượng 1.5–4 kHz", a["hf_energy"], C_AUDIO), ("Chuyển động vật thể (Optical Flow)", v["object_motion"], C_VIDEO),
            ("Chuyển động camera", v["camera_motion"], C_VIDEO), ("Khoảng cách HSV histogram", v["hist_diff"], C_VIDEO)]
    fig2 = make_subplots(rows=len(rows), cols=1, shared_xaxes=True, vertical_spacing=0.02,
                         subplot_titles=[r[0] for r in rows])
    for i, (name, y, c) in enumerate(rows, 1):
        fig2.add_trace(go.Scatter(x=t, y=np.asarray(y)[:n], line=dict(color=c, width=1), name=name,
                                  showlegend=False, hovertemplate="%{y:.3f}"), row=i, col=1)
    for ct in v["cut_times"]:
        fig2.add_vline(x=float(ct), line=dict(color="#999", width=0.6, dash="dot"), row=6, col=1)
    fig2.update_layout(height=760, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", hovermode="x unified")
    fig2.update_annotations(font_size=11, x=0, xanchor="left")
    st.plotly_chart(fig2, width="stretch")
    st.caption("Đường chấm ở hàng cuối = mốc cắt cảnh (Shot Boundary) phát hiện được.")

    if a.get("has_audio", True):
        mel = get_mel(video_path, fp)
        if mel is not None:
            s_db, times, freqs = mel
            fig3 = go.Figure(go.Heatmap(z=s_db, x=times, y=np.round(freqs).astype(int), colorscale="Viridis",
                                        colorbar=dict(title="dB"),
                                        hovertemplate="t=%{x:.1f}s · %{y} Hz · %{z:.0f} dB<extra></extra>"))
            fig3.update_layout(title="Mel-Spectrogram (16 kHz, 64 dải Mel)", height=320,
                               margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Thời gian (s)",
                               yaxis_title="Tần số (Hz, thang Mel)", yaxis_type="category")
            fig3.update_yaxes(nticks=8)
            st.plotly_chart(fig3, width="stretch")

    if use_learned:
        imp = model_bundle["meta"]
        st.caption(f"Mô hình: {imp.get('trained_on')} · đặc trưng: {len(imp.get('features', []))}")

# ---------------------------------------------------------------- tab 4
with tab4:
    st.markdown(r"""
**Bài toán:** video dài (trận đấu, livestream, sự kiện) → video ngắn chỉ gồm các khoảnh khắc đáng xem
(*Video Summarization*, slide [14]).

| Bước | Kỹ thuật | Slide CS232 |
|---|---|---|
| 1. Tách audio | FFmpeg: giải mã → mono → **resample 16 kHz** | [6] Sampling |
| 2. Đặc trưng âm thanh | **RMS → dB**, **STFT**, **Spectral Flux** trên Mel-spectrogram, tỷ lệ năng lượng **1.5–4 kHz** | [6] Biên độ, [8] Spectrogram/Mel |
| 3. Lấy mẫu khung hình | FFmpeg `fps=2`, thu nhỏ 320 px | [12] Frame rate/độ phân giải, [13] Uniform Sampling |
| 4. Đặc trưng hình ảnh | **Optical Flow Farneback** (tách chuyển động camera), **HSV Histogram Difference** + ECR → Shot Boundary, mật độ cắt cảnh | [13] SBD, [14] |
| 5. Hợp nhất | $S(t)=G_\sigma * (w_a S_{audio} + w_v S_{visual})$ hoặc **mô hình AI học từ nhãn Olympic Highlights** | Mục tiêu 3 của môn |
| 6. Chọn đoạn | Tìm đỉnh + mở biên, hoặc **Knapsack 15%** theo shot | [14] Video Summarization |
| 7. Keyframe | Frame giữa mỗi pha | [13] Keyframe Selection |
| 8. Xuất video | FFmpeg cắt chính xác + fade + **H.264/AAC** + concat | Nén video/âm thanh |
""")
