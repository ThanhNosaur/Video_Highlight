# 🎬 Multimodal Auto Video Highlight Generator

**Đồ án môn CS232 – Tính toán Đa phương tiện (UIT)**

Sinh viên: Đặng Tuấn Thanh – 24521617 · Đỗ Ngọc Tuấn Kiệt – 24520900  
GVHD: ThS. Đỗ Văn Tiến

Hệ thống tự động tạo **video highlight** từ video dài (trận bóng đá, esports, sự kiện…) bằng cách kết hợp
**âm thanh** (tiếng hò reo, bình luận viên) và **hình ảnh** (chuyển động, chuyển cảnh). Hệ thống chạy 100% trên CPU
laptop, không cần GPU.

```
Video ──► FFmpeg ──┬─► Âm thanh 16 kHz ─► RMS(dB) · Spectral Flux · Năng lượng 1.5–4 kHz ─► S_audio(t) ─┐
                   │                                                                               ├─► Fusion S(t) ─► Chọn đoạn ─► FFmpeg cắt+ghép ─► highlight.mp4
                   └─► Frame 2 fps ─────► Optical Flow · HSV Histogram (Shot Boundary) · ECR ─► S_visual(t) ┘        (đỉnh / knapsack)     + keyframe
```

<!-- RESULTS_START -->
### Kết quả trên benchmark TVSum (50 video, 20 người chấm mỗi video, 5-fold CV)

| Phương pháp | F1 (%) | Kendall τ | Spearman ρ |
|---|---|---|---|
| Ngẫu nhiên | 15.4 | −0.001 | −0.002 |
| Chỉ âm thanh (heuristic) | 15.4 | 0.015 | 0.019 |
| Chỉ hình ảnh (heuristic) | **21.0** | 0.090 | 0.119 |
| Late fusion (w_a chọn bằng CV) | 20.7 | 0.087 | 0.115 |
| Learned GBM – chỉ hình | 17.9 | 0.073 | 0.097 |
| **Learned GBM – Âm thanh + Hình** | 18.9 | **0.098** | **0.130** |
| *Con người (leave-one-out)* | *25.5* | *0.177* | *0.207* |

- Thêm âm thanh vào mô hình học tăng τ **+34%**, ở cả **10/10 thể loại** (Wilcoxon p = 0.01).
- Hệ thống đạt khoảng 55% mức đồng thuận giữa người với người.
- Tốc độ khoảng **15–23× thời gian thực** trên 1 nhân CPU.
- Chi tiết: [docs/BAO_CAO.md](docs/BAO_CAO.md) mục 4 và [results/](results/).
<!-- RESULTS_END -->

## 1. Cài đặt

Yêu cầu: **Python 3.10+** và **FFmpeg** có trên PATH (Windows: `winget install Gyan.FFmpeg`).

```powershell
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Chạy nhanh

```powershell
# (a) Tạo video mẫu tổng hợp 60 s (có 2 pha gay cấn ở 15–21 s và 40–46 s)
python -m src.synthetic sample_data/synthetic_demo.mp4

# (b) Web Demo
streamlit run app.py

# (c) Dòng lệnh
python -m src.pipeline duong_dan_video.mp4 --preset football --target 90

# (d) Kiểm thử tự động
pytest tests -v
```

**Web Demo** gồm các phần sau:
- Thanh bên: tải video, chọn preset (⚽ Bóng đá / 🎮 Esports / 🎉 Sự kiện / ⚙️ Tùy chỉnh), chọn cách chấm điểm (late fusion hoặc mô hình AI), kéo trọng số và thời lượng.
- Biểu đồ Plotly tương tác: S_audio, S_visual, S(t), các vùng được chọn.
- Bảng mốc thời gian và **keyframe** của từng pha.
- Nút **Cắt & ghép**: xem trực tiếp và tải về `.mp4`.
- Tab *Đặc trưng chi tiết*: RMS, flux, optical flow, histogram diff, các mốc cắt cảnh, **Mel-spectrogram**.

Đặc trưng được cache theo nội dung file, nên khi kéo thanh trượt kết quả cập nhật tức thì.

## 3. Tái lập kết quả đánh giá trên TVSum

TVSum (Song et al., CVPR 2015) là benchmark Video Summarization được nhắc trong slide [14]. Dataset gồm 50 video
thuộc 10 thể loại; mỗi video có 20 người chấm điểm quan trọng.

```powershell
# Tải (~672 MB). Dataset chỉ dùng cho nghiên cứu phi thương mại, KHÔNG phân phối lại.
curl -L -o data/raw/tvsum50_ver_1_1.tgz https://people.csail.mit.edu/yalesong/tvsum/tvsum50_ver_1_1.tgz
python scripts/prepare_tvsum.py                 # giải nén vào data/tvsum50/
python scripts/run_benchmark.py                 # ~10 phút trên CPU 6 nhân → results/ + models/
```

Nhóm có thể đánh giá thêm trên **video tự gán nhãn** (ví dụ clip bóng đá thật): thêm `"ten_clip.mp4": [[start, end], ...]` vào
`sample_data/ground_truth.json`, chép clip vào `sample_data/`, rồi chạy:

```powershell
python scripts/evaluate_custom.py --preset football
```

## 4. Cấu trúc thư mục

```
CS232_VideoHighlight/
├── app.py                     # Web Demo Streamlit
├── src/
│   ├── audio_analyzer.py      # [A] Nhánh âm thanh: 16 kHz, RMS/dB, STFT, Spectral Flux, dải 1.5–4 kHz, Mel-spectrogram
│   ├── video_analyzer.py      # [B] Nhánh video: frame sampling, Optical Flow, HSV histogram SBD, ECR, keyframe
│   ├── fusion_cutter.py       # [B] Late fusion, chọn đỉnh, knapsack, FFmpeg cắt + fade + concat
│   ├── learned_fusion.py      # [A] Mô hình AI (Ridge / Gradient Boosting) học fusion từ nhãn người
│   ├── evaluate.py            # [A] P/R/F1/IoU, giao thức TVSum (F-score knapsack, Kendall τ, Spearman ρ)
│   ├── pipeline.py            # Pipeline end-to-end, preset, cache, CLI
│   ├── synthetic.py           # Sinh video giả lập có highlight biết trước (test/demo)
│   └── utils.py               # FFmpeg/ffprobe, chuẩn hóa robust, làm mượt
├── scripts/
│   ├── prepare_tvsum.py       # Giải nén TVSum
│   ├── run_benchmark.py       # Benchmark TVSum + vẽ biểu đồ 300 DPI + huấn luyện mô hình cuối
│   └── evaluate_custom.py     # Đánh giá trên video tự gán nhãn (ground_truth.json)
├── tests/test_pipeline.py     # 7 test end-to-end (pytest)
├── models/learned_fusion.joblib
├── results/                   # CSV + figures/ (biểu đồ cho báo cáo)
├── docs/
│   ├── BAO_CAO.md             # Báo cáo đồ án
│   ├── VAN_DAP.md             # Hơn 40 câu hỏi ôn vấn đáp kèm đáp án
│   └── PLAN_v1_goc.md         # Kế hoạch ban đầu (lưu lại để đối chiếu)
├── sample_data/               # Video mẫu + ground_truth.json
└── Slide CS232/               # Slide bài giảng của môn (chỉ để ở máy, không đưa lên GitHub)
```

Slide thuyết trình (19 slide, có ghi chú cho người nói) nằm ở bản online:
https://claude.ai/artifact/F7Yswo84KQmWnziFFVmaAH — xuất được ra PDF/PowerPoint từ trang đó.

## 5. Phân công

| | Thành viên A – Đặng Tuấn Thanh (24521617)<br>Âm thanh & Đánh giá | Thành viên B – Đỗ Ngọc Tuấn Kiệt (24520900)<br>Video, Fusion & Demo |
|---|---|---|
| Code | `audio_analyzer.py`, `evaluate.py`, `learned_fusion.py`, `scripts/run_benchmark.py` | `video_analyzer.py`, `fusion_cutter.py`, `pipeline.py`, `app.py` |
| Lý thuyết | Sampling 16 kHz, RMS/dB, STFT, Mel, Spectral Flux; TVSum, F-score, Kendall τ, cross-validation | HSV, histogram, Bhattacharyya, ECR, Optical Flow; fusion, knapsack, FFmpeg/H.264 |

## 6. Tài liệu tham khảo

- Z.-N. Li, M. S. Drew, *Fundamentals of Multimedia*, Springer, 2014.
- Y. Song et al., "TVSum: Summarizing Web Videos Using Titles," CVPR 2015.
- K. Zhang et al., "Video Summarization with Long Short-term Memory," ECCV 2016 (giao thức F-score knapsack 15%).
- M. Otani et al., "Rethinking the Evaluation of Video Summaries," CVPR 2019 (Kendall τ / Spearman ρ).
- G. Farnebäck, "Two-Frame Motion Estimation Based on Polynomial Expansion," SCIA 2003.
- R. Zabih et al., "A Feature-Based Algorithm for Detecting and Classifying Scene Breaks," ACM MM 1995 (ECR).
- B. McFee et al., "librosa: Audio and Music Signal Analysis in Python," SciPy 2015.
