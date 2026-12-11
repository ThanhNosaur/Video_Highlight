# CS232 – Tính toán Đa phương tiện (UIT): Kế hoạch & Ghi chú Triển khai Đồ án

> **File bàn giao cho phiên làm việc mới tại `c:\Users\FX517ZC\Documents\CS232_VideoHighlight`.**
> Đọc file này đầu tiên để nắm toàn bộ bối cảnh môn học, môi trường máy, kiến trúc, phân công 2 người và kế hoạch triển khai chi tiết.

---

## 1. Bối cảnh Môn học & Yêu cầu (Notes quan trọng)

- **Môn học:** CS232 – Tính toán đa phương tiện (*Introduction to Multimedia Computing*), Khoa KHMT, ĐH Công nghệ Thông tin – ĐHQG TP.HCM (**UIT**).
- **Giảng viên:** ThS. Đỗ Văn Tiến (`tiendv@uit.edu.vn`, chuyên Thị giác máy tính, CS-UIT AI CLUB), cùng Thầy Trần Doãn Thuyên & Thầy Lê Trần Trọng Khiêm.
- **Hình thức đánh giá (theo Slide giới thiệu môn học):**
  - Quá trình: 25% | Thi cuối kỳ: 25% | **Đồ án (Vấn đáp): 50% tổng điểm**.
  - **Nhóm:** **2 sinh viên** (cần chia việc cân đối 50/50, mỗi bạn đều có module code + phần lý thuyết độc lập để trả lời vấn đáp).
- **Mục tiêu môn học cần bám sát (Slide 8):**
  - Mục tiêu 3: *Tích hợp các dạng dữ liệu vào việc xây dựng các mô hình AI*.
  - Mục tiêu 4: *Xây dựng được các ứng dụng thực tế*.
- **Liên kết trực tiếp với bộ Slide CS232:**
  - Chương **Âm thanh (`[6]–[8]`)**: lấy mẫu 16 kHz, năng lượng sóng âm (RMS), biến đổi **STFT/FFT**, **Spectral Flux**.
  - Chương **Video (`[12]–[14]`)**: không gian màu HSV, tách cảnh (**Shot Boundary Detection**), ước lượng chuyển động (**Optical Flow**), cắt ghép luồng video (**FFmpeg**).
- **Lưu ý phong cách đồ án người dùng mong muốn:**
  - **Giải quyết bài toán thực tế đời thường**, demo trực quan ngay tại lớp.
  - **Vừa sức, dễ hiểu, ít khái niệm rối** để tự tin trả lời vấn đáp (không dùng y khoa, không trùng bài lab *Tìm kiếm ảnh tương tự* đã làm trên lớp).
  - Thời gian hoàn thiện mục tiêu: **7 ngày** (kể cả code, đánh giá, web demo, báo cáo, slide và ôn vấn đáp).

---

## 2. Môi trường Máy Cá nhân (Đã kiểm tra sẵn)

- **Hệ điều hành:** Windows (PowerShell 5.1).
- **Python:** `Python 3.11.9` (đã cài sẵn).
- **FFmpeg:** `FFmpeg 9.0.2` đã cài sẵn trên PATH (`Gyan.FFmpeg`).
- **PyTorch / GPU:** Máy cá nhân không cài sẵn `torch` ở môi trường global và không muốn phụ thuộc quota GPU Colab/Kaggle → **thiết kế chạy mượt 100% trên CPU laptop thường** trong môi trường ảo `venv`.

---

## 3. Các quyết định nhỏ cần chốt khi bắt đầu phiên mới

1. **Thể loại video demo chính:** Tối ưu preset cho **Bóng đá**, **Esports (LMHT / Valorant)**, hay **cả hai** (chọn preset trên giao diện Streamlit)?
2. **Mức độ AI tích hợp:**
   - **Mức Chuẩn *(Khuyên dùng — chạy siêu nhanh trên CPU, vấn đáp 100% nhẹ nhàng)*:** Audio DSP (`RMS + Spectral Flux + High-Freq Ratio`) + Video CV (`Shot Boundary + Optical Flow + Shot Density`) + tùy chọn mô hình AI âm thanh nhẹ (`YAMNet` ONNX nhận diện tiếng hò reo/vỗ tay).
   - **Mức Mở rộng:** Thêm `CLIP` (PyTorch) để chấm điểm ngữ nghĩa khung hình ăn mừng / bảng tỷ số.

---

## 4. Kiến trúc Hệ thống (Multimodal Auto Video Highlight Generator)

```mermaid
flowchart TD
    V["Video đầu vào (.mp4, 5-30 phút)"] --> A0["Tách Audio 16kHz Mono (FFmpeg)"]
    V --> B0["Đọc luồng Video giảm mẫu 2fps, 320x180 (OpenCV)"]

    subgraph BranchA ["Nhánh 1: Âm thanh (Thành viên A)"]
        A0 --> A1["Năng lượng RMS theo từng giây"]
        A0 --> A2["STFT / Spectral Flux (đột biến phổ tần)"]
        A0 --> A3["Tỷ lệ dải tần cao / AI YAMNet (tùy chọn)"]
        A1 --> AS["Điểm Âm thanh chuẩn hóa S_audio(t)"]
        A2 --> AS
        A3 --> AS
    end

    subgraph BranchB ["Nhánh 2: Video (Thành viên B)"]
        B0 --> B1["Tách cảnh Shot Boundary (HSV Histogram Diff)"]
        B0 --> B2["Ước lượng chuyển động (Farneback Optical Flow)"]
        B1 --> B3["Mật độ chuyển cảnh Shot-Density (pha quay chậm/ăn mừng)"]
        B2 --> VS["Điểm Video chuẩn hóa S_visual(t)"]
        B3 --> VS
    end

    AS --> F["Hợp nhất Đa phương thức: S(t) = w_a * S_audio(t) + w_v * S_visual(t) + Gaussian Smooth"]
    VS --> F

    F --> P["Peak Detection + Mở rộng biên (-pre_pad, +post_pad) + Gộp đoạn trùng"]
    P --> C["Cắt & Ghép Video Highlight mượt mà (FFmpeg)"]
    C --> UI["Streamlit Web App: Biểu đồ độ gay cấn + Bảng mốc giây + Phát & Tải Video Highlight"]
    F --> EV["Module Đánh giá (Thành viên A): Precision / Recall / F1 / IoU (Audio vs Video vs Fusion)"]
```

---

## 5. Phân công 50/50 cho Nhóm 2 Người

| Hạng mục | **Thành viên A (50% — Nhánh Âm thanh & Đánh giá)** | **Thành viên B (50% — Nhánh Video, Fusion & Web Demo)** |
| :--- | :--- | :--- |
| **Module Code** | `src/audio_analyzer.py`, `src/evaluate.py` | `src/video_analyzer.py`, `src/fusion_cutter.py`, `app.py` |
| **Lý thuyết CS232** | Lấy mẫu âm thanh (16 kHz), năng lượng RMS, biến đổi **STFT/FFT**, **Spectral Flux**, AI phân loại âm thanh (`YAMNet`). | Không gian màu HSV, **Shot Boundary Detection**, **Optical Flow**, nén/cắt ghép luồng Video bằng **FFmpeg**. |
| **Thực nghiệm** | Gắn nhãn ground-truth mốc giây highlight cho 3–5 video test, chạy so sánh **Audio-only vs Video-only vs Multimodal Fusion** (`Precision, Recall, F1, IoU`) và xuất biểu đồ 300 DPI. | Tinh chỉnh trọng số Fusion $(w_a, w_v)$, ngưỡng cắt, hiệu ứng chuyển đoạn FFmpeg và hoàn thiện giao diện Web Demo tương tác. |
| **Vấn đáp** | Trả lời phần xử lý tín hiệu âm thanh, phổ tần số, và ý nghĩa bảng chỉ số đánh giá. | Trả lời phần xử lý khung hình video, Optical Flow, thuật toán hợp nhất & chọn đoạn highlight, và điều khiển Demo trực tiếp. |

---

## 6. Cấu trúc Dự án & Đặc tả từng Module

```text
CS232_VideoHighlight/
├── PLAN_AND_NOTES.md            # File kế hoạch & ghi chú này
├── README.md                    # Hướng dẫn cài đặt, chạy & tổng quan đồ án
├── requirements.txt             # Thư viện Python nhẹ, chạy mượt trên CPU
├── app.py                       # Giao diện Web Demo tương tác (Streamlit)
├── src/
│   ├── __init__.py
│   ├── audio_analyzer.py        # [Bạn A] Phân tích âm thanh (RMS, Spectral Flux, High-Freq / YAMNet)
│   ├── video_analyzer.py        # [Bạn B] Phân tích video (Shot Boundary, Optical Flow, Shot Density)
│   ├── fusion_cutter.py         # [Bạn B] Hợp nhất điểm, Peak Detection & Cắt ghép FFmpeg
│   └── evaluate.py              # [Bạn A] Đánh giá định lượng (Audio vs Video vs Fusion) + Vẽ biểu đồ
├── tests/
│   └── test_pipeline.py         # Kiểm thử tự động end-to-end bằng video tổng hợp
└── sample_data/                 # File mẫu ground_truth.json và video test
```

### Đặc tả kỹ thuật từng file

1. **`requirements.txt`**:
   `numpy>=1.24`, `scipy>=1.11`, `librosa>=0.10`, `opencv-python>=4.9`, `scenedetect>=0.6`, `streamlit>=1.35`, `plotly>=5.20`, `matplotlib>=3.8`, `pytest>=8.0` *(+ `onnxruntime` nếu bật YAMNet)*.

2. **`src/audio_analyzer.py` *(Bạn A)***:
   - Dùng `ffmpeg` tách audio `.wav` (`16 kHz`, mono).
   - Tính theo từng giây `t`: `rms` (năng lượng), `spectral_flux` (`librosa.onset.onset_strength`), `high_freq_ratio` (dải `1.5–4 kHz` đặc trưng tiếng hò reo/phấn khích).
   - Chuẩn hóa robust (`percentile clipping` 2%–98% → `[0, 1]`), trả về `dict(timestamps, rms, spectral_flux, audio_score)`.

3. **`src/video_analyzer.py` *(Bạn B)***:
   - Đọc video ở `sample_fps = 2` và resize `320×180` (nhanh gấp 15–30× trên CPU).
   - Tính `motion` bằng **Farneback Optical Flow** (`cv2.calcOpticalFlowFarneback`) trên ảnh xám.
   - Tính `shot_density` bằng khoảng cách **HSV Color Histogram** giữa 2 frame liên tiếp → đếm mật độ chuyển cảnh trong cửa sổ trượt `±3 giây` (đặc trưng pha quay chậm/ăn mừng).
   - Chuẩn hóa robust về `[0, 1]`, trả về `dict(timestamps, motion, shot_density, visual_score)`.

4. **`src/fusion_cutter.py` *(Bạn B)***:
   - Hợp nhất: $S(t) = \text{GaussianSmooth}(w_a S_{\text{audio}}(t) + w_v S_{\text{visual}}(t), \sigma=1.5)$.
   - Chọn đỉnh bằng `scipy.signal.find_peaks` (hoặc chọn Top-K đoạn theo tổng thời lượng mong muốn), mở rộng biên `[-pre_pad, +post_pad]` (mặc định `-5s/+5s`), gộp các đoạn chồng lấp.
   - Xuất `highlight.mp4` bằng `FFmpeg` (`libx264 + aac`, đồng bộ hình–tiếng).

5. **`src/evaluate.py` *(Bạn A)***:
   - Đọc `sample_data/ground_truth.json` (format `{"video.mp4": [[start_s, end_s], ...]}`).
   - Chạy so sánh 3 cấu hình: `Audio-only (1.0, 0.0)`, `Video-only (0.0, 1.0)`, `Multimodal Fusion (0.6, 0.4)`.
   - Tính `Precision`, `Recall`, `F1-Score`, `Temporal IoU`, `Compression Ratio` → xuất CSV + 2 biểu đồ PNG 300 DPI cho báo cáo.

6. **`app.py` *(Web Demo Streamlit — Bạn B)***:
   - Sidebar: tải video `.mp4`, chọn Preset (*Bóng đá / Esports / Tùy chỉnh*), thanh trượt `w_audio / w_video`, thời lượng highlight mục tiêu, `pre_pad / post_pad`.
   - Hiển thị: Biểu đồ tương tác **Plotly** (3 đường Audio/Video/Fusion + tô vùng được cắt), bảng mốc giây từng pha highlight, trình phát video highlight trực tiếp + nút tải `.mp4`.

7. **`tests/test_pipeline.py`**:
   - Tạo video `.mp4` giả lập dài 30s (`0–10s` & `20–30s` tĩnh/êm; `12–18s` chuyển động mạnh + chuyển cảnh + âm thanh lớn tần số cao).
   - Kiểm chứng tự động bằng `pytest tests/test_pipeline.py -v`:
     - `analyze_audio()` và `analyze_video()` chấm đoạn `12–18s` cao hơn > 2× đoạn tĩnh.
     - `fusion_cutter` chọn đúng khoảng chồng lấp `[12, 18]` (`IoU >= 0.6`) và xuất file `.mp4` hợp lệ.
     - `evaluate.py` xuất CSV & PNG không lỗi.

---

## 7. Lộ trình 7 ngày cho Nhóm 2 Người

- **Ngày 1:** Tạo `venv`, cài `requirements.txt`, code toàn bộ `src/` + `app.py` và chạy pass `pytest tests/test_pipeline.py -v`.
- **Ngày 2:** Chọn 3–5 clip bóng đá / Esports (5–15 phút), gán nhãn ground-truth vào `sample_data/ground_truth.json`.
- **Ngày 3:** Chạy `src/evaluate.py` lấy bảng đối chứng (*Audio vs Video vs Fusion*) và xuất biểu đồ 300 DPI.
- **Ngày 4:** Test kỹ giao diện `streamlit run app.py` trên các clip thật, tinh chỉnh tham số preset.
- **Ngày 5–6:** Viết báo cáo (chia 50/50 theo nhánh Âm thanh & nhánh Video) + làm ~15 slide thuyết trình.
- **Ngày 7:** Chạy thử demo trên máy mang đi bảo vệ & ôn bộ câu hỏi vấn đáp (bám sát slide CS232).
