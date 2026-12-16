# CS232 – Tính toán Đa phương tiện (UIT): Kế hoạch & Ghi chú Đồ án (v2)

> **Đọc file này đầu tiên.** Bản kế hoạch gốc (v1) được lưu ở [.docs/PLAN_v1_goc.md](.docs/PLAN_v1_goc.md).
> Trạng thái hiện tại: **toàn bộ code, đánh giá, demo, báo cáo nháp, bộ câu hỏi vấn đáp đã xong.** Phần còn lại cho
> nhóm làm nằm ở mục 5 (*Việc còn lại*).
>
> **Cập nhật 2026-12-17:** benchmark TVSum đã được thay bằng **Olympic Highlights**: 16 video huấn luyện và CV,
> 4 video giải London 2017 làm test (SportCLIP thử rồi bỏ vì cách quay khác hẳn), metric F1 theo frame, F1 theo lượt thi và AP. Các mục nhắc tới TVSum bên dưới là lịch sử của bản v2;
> cách chạy hiện tại xem README mục 3. Báo cáo và câu hỏi vấn đáp trong `.docs/` cần cập nhật số liệu mới.
>
> **Bỏ preset (2026-12-17):** app, CLI và `evaluate_custom.py` chọn đoạn như benchmark (giữ 25% thời lượng, nối đoạn
> < 2 s). Web Demo lấy bộ Olympic làm trung tâm: video có nhãn hiện điểm F1/AP và tab so sánh phương pháp. Mục 4.7
> của báo cáo cần số mới: Audio-only F1 1.000, Video-only 0.958, Fusion 1.000 (`results/custom_eval.csv`).

---

## 1. Bối cảnh môn học (tóm tắt từ slide)

- **CS232 – Tính toán Đa phương tiện**, 4 tín chỉ (3 LT + 1 TH). Giảng viên: ThS. Đỗ Văn Tiến (tiendv@uit.edu.vn),
  Thầy Trần Doãn Thuyên, Thầy Lê Trần Trọng Khiêm.
- **Đánh giá:** Quá trình 25% · **Đồ án (thuyết trình + vấn đáp) 50%** · Cuối kỳ 25%. Nhóm 2–3 sinh viên.
- **Mục tiêu môn học cần bám:** (3) *Tích hợp các dạng dữ liệu vào việc xây dựng các mô hình AI*;
  (4) *Xây dựng được các ứng dụng thực tế*.
- **Thư viện slide gợi ý:** OpenCV, numpy/pandas, TensorFlow/PyTorch.
- **Nội dung slide liên quan trực tiếp đồ án:**
  - [6] Sampling, Quantization, Amplitude/dB · [7] Downsampling, Lossy/Lossless, WAV/AAC/MP3
  - [8] Miền thời gian vs tần số, **Spectrogram, Mel-Spectrogram**
  - [9]–[11] Ảnh số, không gian màu, histogram
  - [12] Frame rate, độ phân giải, aspect ratio, *multimodal learning*
  - [13] **Shot Boundary Detection** (Histogram Difference, **ECR**, Optical Flow), **Frame Sampling**, **Keyframe Selection**
  - [14] **Video Summarization** (pipeline + dataset **SumMe, TVSum**), Action Recognition, Object Tracking

## 2. Những thay đổi so với kế hoạch v1 (và lý do)

| # | Kế hoạch v1 | Bản v2 (đã làm) | Lý do |
|---|---|---|---|
| 1 | Tự gán nhãn 3–5 clip bóng đá | Đánh giá trên **benchmark TVSum** (50 video × 20 người chấm), giữ thêm script đánh giá clip tự gán nhãn | Clip tự gán nhãn ít, chủ quan, dễ bị hỏi "nhãn ai gán?". TVSum có trong slide [14], khách quan, theo giao thức của bài báo. Không vướng bản quyền video bóng đá. |
| 2 | Chỉ có heuristic DSP (+ YAMNet tùy chọn) | Thêm **Learned Fusion**: Ridge + Gradient Boosting học từ nhãn người, 5-fold CV | Bám đúng **Mục tiêu 3** (mô hình AI tích hợp đa dạng dữ liệu). Chạy CPU vài giây, giải thích được. |
| 3 | YAMNet / CLIP | Bỏ (để ở mục Hướng phát triển) | Nặng, phải tải model, khó trả lời vấn đáp |
| 4 | Chỉ F1/IoU | Thêm **Kendall τ / Spearman ρ**, baseline ngẫu nhiên, **mức đồng thuận con người**, ablation từng đặc trưng, phân tích theo thể loại | F-score knapsack có nhược điểm đã biết (Otani 2019) → thể hiện hiểu sâu |
| 5 | Chọn đỉnh | Thêm chế độ **Knapsack 15% theo shot** (giao thức chuẩn) | Đúng chuẩn Video Summarization |
| 6 | — | Thêm **ECR**, tách **chuyển động camera vs vật thể**, **loud-contrast**, **Keyframe**, **Mel-spectrogram** trên web | Mỗi thứ gắn với 1 slide cụ thể → dễ ăn điểm vấn đáp |
| 7 | OpenCV đọc từng frame | **FFmpeg pipe** (`fps=2,scale=320`) cho cả audio & video, cache theo nội dung file | Nhanh hơn nhiều, không file tạm; kéo slider trên web cập nhật tức thì |

## 3. Kiến trúc & file

Xem [README.md](README.md) (cấu trúc thư mục, lệnh chạy) và [.docs/BAO_CAO.md](.docs/BAO_CAO.md) (chi tiết thuật toán).

```
Video ─► FFmpeg ─┬─► 16 kHz mono ─► RMS(dB) · loud-contrast · Spectral Flux · năng lượng 1.5–4 kHz ─► S_audio ─┐
                 └─► 2 fps 320px ─► Optical Flow (camera/vật thể) · HSV hist (SBD) · ECR · mật độ cắt ─► S_visual ┤
                                                                                                             ▼
                        late fusion (w_a, w_v) hoặc learned fusion (GBM) ─► S(t) ─► đỉnh / knapsack ─► FFmpeg ─► highlight.mp4
```

## 4. Phân công 50/50 (đề xuất – nhóm có thể đổi)

| | **Thành viên A – Đặng Tuấn Thanh (24521617)** | **Thành viên B – Đỗ Ngọc Tuấn Kiệt (24520896)** |
|---|---|---|
| Code phụ trách (phải đọc hiểu từng dòng) | `src/audio_analyzer.py`, `src/evaluate.py`, `src/learned_fusion.py`, `scripts/run_benchmark.py`, `scripts/evaluate_custom.py` | `src/video_analyzer.py`, `src/fusion_cutter.py`, `src/pipeline.py`, `app.py`, `src/synthetic.py`, `tests/` |
| Lý thuyết vấn đáp | Câu 6–14, 30–36 trong [.docs/VAN_DAP.md](.docs/VAN_DAP.md) | Câu 15–29 trong [.docs/VAN_DAP.md](.docs/VAN_DAP.md) |
| Thuyết trình | Slide bài toán, nhánh âm thanh, thực nghiệm | Slide nhánh video, fusion, demo trực tiếp |
| Cả hai | Câu 1–5, 37–40 | |

## 5. Việc còn lại cho nhóm (checklist)

- [x] **Điền họ tên + MSSV** vào trang đầu [.docs/BAO_CAO.md](.docs/BAO_CAO.md) và slide.
- [x] Slide thuyết trình (19 slide, có ghi chú người nói): https://claude.ai/artifact/F7Yswo84KQmWnziFFVmaAH —
      điền tên/MSSV/GVHD ở slide 1 và 18, xuất PDF/PPTX nếu cần nộp.
- [ ] Bạn còn lại: đọc README → `uv sync --locked` → `uv run pytest tests -v` → `uv run streamlit run app.py`, chạy thử trên máy mình.
- [ ] **Chuẩn bị 1–2 clip demo thật** (bóng đá / esports 5–15 phút) cho buổi vấn đáp. Nên chạy trước 1 lần cho có cache. Nếu muốn có số liệu riêng cho clip đó: gán nhãn mốc highlight vào `sample_data/ground_truth.json` rồi chạy
      `uv run python scripts/evaluate_custom.py`.
- [ ] Đọc lại báo cáo, chỉnh văn phong; xuất Word/PDF nếu thầy yêu cầu nộp file.
- [ ] Mỗi người ôn phần vấn đáp của mình; tập demo (mở web → chọn video → phân tích → kéo slider → xuất video).
- [x] Khởi tạo git & đẩy lên GitHub. `.gitignore` đã loại `.venv`, `.cache`, `outputs`, `data/` (TVSum
      **không được phép phân phối lại**).

## 6. Môi trường đã kiểm tra

- Windows 11, Python 3.12, FFmpeg 9.1 (Gyan) trên PATH, CPU i7-13650HX (20 luồng), không dùng GPU.
- Môi trường `.venv` được quản lý bằng `uv sync --locked` từ `pyproject.toml` và `uv.lock`. Lưu ý console Windows mặc định cp1252 → các script đã tự ép UTF-8
  (`setup_console()`), nếu vẫn lỗi in tiếng Việt thì đặt `set PYTHONIOENCODING=utf-8`.

## 7. Ghi chú kỹ thuật quan trọng

- Trục thời gian chung bước **0.5 s** cho mọi đặc trưng (khớp 2 fps).
- Cache phân tích: `.cache/analysis/<sha1>_0.5.npz` – xóa thư mục này nếu đổi thuật toán trích đặc trưng.
- Mô hình cho web: `models/learned_fusion.joblib` (được tạo bởi `scripts/run_benchmark.py`). Nếu thiếu file này, web
  tự ẩn lựa chọn "AI Learned Fusion".
- Shot dùng cho knapsack lấy từ chính bộ phát hiện chuyển cảnh của nhóm (chia nhỏ shot > 6 s), **không phải KTS** như
  các bài báo → số F1 không so trực tiếp tuyệt đối với bảng của bài báo, nhưng so sánh giữa các phương pháp trong
  đồ án là công bằng (cùng tập shot).
