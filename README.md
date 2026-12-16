# 🎬 Multimodal Auto Video Highlight Generator

**Đồ án môn CS232 – Tính toán Đa phương tiện (UIT)**

Sinh viên: Đặng Tuấn Thanh – 24521617 · Đỗ Ngọc Tuấn Kiệt – 24520896  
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
### Kết quả trên benchmark TVSum (50 video, 20 người chấm mỗi video, 5-fold CV × 20 lần chia fold)

| Phương pháp | F1 (%) | Kendall τ | Spearman ρ |
|---|---|---|---|
| Ngẫu nhiên | 15.3 | −0.001 | −0.002 |
| Chỉ âm thanh (heuristic) | 15.3 | 0.015 | 0.019 |
| **Chỉ hình ảnh (heuristic)** | **21.0** | **0.090** | 0.119 |
| Late fusion (w_a chọn bằng CV) | **21.0** ± 0.2 | 0.088 ± 0.001 | 0.117 ± 0.002 |
| Learned GBM – chỉ hình | 17.8 ± 0.5 | 0.073 ± 0.006 | 0.097 ± 0.008 |
| Learned GBM – Âm thanh + Hình | 18.7 ± 0.6 | 0.087 ± 0.006 | 0.116 ± 0.008 |
| **Learned Ridge – chỉ hình** | 20.3 ± 0.6 | **0.090** ± 0.005 | **0.120** ± 0.006 |
| Learned Ridge – Âm thanh + Hình | 19.6 ± 0.4 | 0.082 ± 0.006 | 0.109 ± 0.009 |
| *Con người (leave-one-out)* | *25.5* | *0.177* | *0.207* |

± là độ lệch chuẩn giữa 20 lần chia fold (các phương pháp không huấn luyện thì không phụ thuộc cách chia).

- Hệ thống đạt khoảng một nửa mức đồng thuận giữa người với người, vượt xa ngẫu nhiên (p < 10⁻⁶).
- Thêm âm thanh giúp GBM (τ **+19%**, Wilcoxon p = 0.028) nhưng làm Ridge giảm nhẹ. Chưa mô hình học nào vượt heuristic
  hình ảnh.
- Tốc độ khoảng **19–35× thời gian thực** với 1 tiến trình trên CPU.
- Chi tiết: [docs/BAO_CAO.md](docs/BAO_CAO.md) mục 4 và [results/](results/).
<!-- RESULTS_END -->

## 1. Cài đặt

Yêu cầu: **uv** và **FFmpeg** có trên PATH. Cài một lần theo hệ điều hành:

**Windows** (chạy được ở cả CMD và PowerShell)

```bat
winget install astral-sh.uv
winget install Gyan.FFmpeg
```

**Linux** (Ubuntu/Debian)

```bash
sudo apt update
sudo apt install -y curl ffmpeg
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**macOS** (cần [Homebrew](https://brew.sh), macOS 15 trở lên, chip Apple Silicon)

```bash
brew install uv ffmpeg
```

Máy Mac chip Intel hoặc macOS cũ hơn chưa được hỗ trợ: một số thư viện đã khóa (`llvmlite`, `opencv-python-headless`)
không có bản cài sẵn. Cách cài uv khác: https://docs.astral.sh/uv/getting-started/installation/.

Mở lại terminal để nhận PATH mới, vào thư mục dự án rồi cài thư viện (giống nhau trên mọi hệ điều hành):

```bash
uv sync --locked
```

uv tự tạo `.venv`, tải Python 3.12 nếu cần (theo `.python-version`) và cài dependency từ `uv.lock`,
bao gồm nhóm `dev` để chạy kiểm thử. Không cần kích hoạt môi trường khi dùng `uv run`.
Dự án khóa ở Python 3.12 và `scikit-learn==1.9.1` (đúng phiên bản đã lưu `models/learned_fusion.joblib`); nếu nâng
scikit-learn thì phải chạy lại `scripts/run_benchmark.py` để lưu lại mô hình.
Dependency được khai báo trong `pyproject.toml`; khi thêm thư viện dùng `uv add ten_thu_vien`
(hoặc `uv add --dev ten_thu_vien` cho công cụ phát triển) và lưu cả `pyproject.toml` lẫn `uv.lock` vào Git.

## 2. Chạy nhanh

Các lệnh dưới đây giống nhau trên Windows (CMD, PowerShell), Linux và macOS.

(a) Web Demo:

```bash
uv run streamlit run app.py
```

(b) Dòng lệnh:

```bash
uv run python -m src.pipeline duong_dan_video.mp4 --preset football --target 90
```

(c) Kiểm thử tự động:

```bash
uv run pytest tests -v
```

(d) Tạo lại video mẫu tổng hợp 60 s (có 2 pha gay cấn ở 15–21 s và 40–46 s):

```bash
uv run python -m src.synthetic sample_data/synthetic_demo.mp4
```

**Web Demo** gồm các phần sau:
- Thanh bên: tải video, chọn preset (⚽ Bóng đá / 🎮 Esports / 🎉 Sự kiện / ⚙️ Tùy chỉnh), chọn cách chấm điểm (late fusion hoặc mô hình AI), kéo trọng số và thời lượng.
- Biểu đồ Plotly tương tác: S_audio, S_visual, S(t), các vùng được chọn.
- Bảng mốc thời gian và **keyframe** của từng pha.
- Nút **Cắt & ghép**: xem trực tiếp và tải về `.mp4`.
- Tab *Đặc trưng chi tiết*: RMS, flux, optical flow, histogram diff, các mốc cắt cảnh, **Mel-spectrogram**.

Đặc trưng được cache theo nội dung file, nên khi kéo thanh trượt kết quả cập nhật tức thì.

## 3. Tái lập kết quả đánh giá trên TVSum

TVSum (Song et al., CVPR 2015) là benchmark Video Summarization được giới thiệu trong bài giảng [2, bài 14]. Dataset gồm 50 video
thuộc 10 thể loại; mỗi video có 20 người chấm điểm quan trọng.

Tạo thư mục và tải dataset (~672 MB). Dataset chỉ dùng cho nghiên cứu phi thương mại, **không phân phối lại**.

**Windows** (chạy được ở cả CMD và PowerShell)

```bat
mkdir data\raw
curl.exe -L -o data/raw/tvsum50_ver_1_1.tgz https://people.csail.mit.edu/yalesong/tvsum/tvsum50_ver_1_1.tgz
```

**Linux / macOS**

```bash
mkdir -p data/raw
curl -L -o data/raw/tvsum50_ver_1_1.tgz https://people.csail.mit.edu/yalesong/tvsum/tvsum50_ver_1_1.tgz
```

Giải nén vào `data/tvsum50/` rồi chạy benchmark (khoảng 5 phút trên laptop 20 luồng, ghi đè `results/` và `models/`), giống nhau
trên mọi hệ điều hành:

```bash
uv run python scripts/prepare_tvsum.py
uv run python scripts/run_benchmark.py
```

Benchmark lặp lại 5-fold CV với 20 cách chia fold (đổi bằng `--repeats`). Ngoài bảng tổng hợp `tvsum_summary.csv`, thư mục
`results/` có `tvsum_repeated_cv.csv` (điểm từng lần chia) và `tvsum_significance.csv` (so sánh theo cặp, p Wilcoxon).

Số liệu trên video tổng hợp (báo cáo, mục 4.7) tạo lại bằng preset *Sự kiện*:

```bash
uv run python scripts/evaluate_custom.py --preset event
```

Nhóm có thể đánh giá thêm trên **video tự gán nhãn** (ví dụ clip bóng đá thật): thêm `"ten_clip.mp4": [[start, end], ...]` vào
`sample_data/ground_truth.json`, chép clip vào `sample_data/`, rồi chạy:

```bash
uv run python scripts/evaluate_custom.py --preset football
```

Mỗi preset lưu vào file riêng: `results/custom_eval_<preset>.csv` và `results/figures/custom_eval_<preset>.png`.

## 4. Cấu trúc thư mục

```
CS232_VideoHighlight/
├── app.py                     # Web Demo Streamlit
├── pyproject.toml             # Metadata, dependency và nhóm dev cho uv
├── uv.lock                    # Phiên bản dependency đã khóa
├── .python-version            # Python mặc định (3.12)
├── src/
│   ├── audio_analyzer.py      # Nhánh âm thanh: 16 kHz, RMS/dB, STFT, Spectral Flux, dải 1.5–4 kHz, Mel-spectrogram
│   ├── video_analyzer.py      # Nhánh video: frame sampling, Optical Flow, HSV histogram SBD, ECR, keyframe
│   ├── fusion_cutter.py       # Late fusion, chọn đỉnh, knapsack, FFmpeg cắt + fade + concat
│   ├── learned_fusion.py      # Mô hình AI (Ridge / Gradient Boosting) học fusion từ nhãn người
│   ├── evaluate.py            # P/R/F1/IoU, giao thức TVSum (F-score knapsack, Kendall τ, Spearman ρ)
│   ├── pipeline.py            # Pipeline end-to-end, preset, cache, CLI
│   ├── synthetic.py           # Sinh video giả lập có highlight biết trước (test/demo)
│   └── utils.py               # FFmpeg/ffprobe, chuẩn hóa robust, làm mượt
├── scripts/
│   ├── prepare_tvsum.py       # Giải nén TVSum
│   ├── run_benchmark.py       # Benchmark TVSum + vẽ biểu đồ 300 DPI + huấn luyện mô hình cuối
│   └── evaluate_custom.py     # Đánh giá trên video tự gán nhãn (ground_truth.json)
├── tests/                     # 45 test (pytest)
│   ├── test_pipeline.py       # 7 test end-to-end trên video tổng hợp
│   ├── test_regressions.py    # 12 test hồi quy: video ngắn, chọn đoạn, knapsack, CLI, web
│   ├── test_readme_commands.py # 3 test: lệnh tạo video mẫu, lệnh đánh giá, phiên bản model
│   ├── test_robustness.py     # 15 test: cache hỏng, video hỏng/cụt, upload trùng tên, link ?video=
│   ├── test_evaluate.py       # 8 test: chia fold lặp lại, kiểm định theo cặp
│   └── conftest.py            # Cache riêng cho từng test
├── models/learned_fusion.joblib
├── results/                   # CSV + figures/ (biểu đồ cho báo cáo)
├── docs/
│   ├── BAO_CAO.md             # Báo cáo đồ án
│   ├── VAN_DAP.md             # Hơn 40 câu hỏi ôn vấn đáp kèm đáp án
│   └── PLAN_v1_goc.md         # Kế hoạch ban đầu (lưu lại để đối chiếu)
└── sample_data/               # Video mẫu + ground_truth.json
```

## 5. Tài liệu tham khảo

**Giáo trình và bài giảng**

1. Z.-N. Li, M. S. Drew, J. Liu, *Fundamentals of Multimedia*, 2nd ed., Springer, 2014.
2. ThS. Đỗ Văn Tiến, *Slide bài giảng CS232 – Tính toán Đa phương tiện*, Khoa Khoa học Máy tính, Trường Đại học Công nghệ
   Thông tin (UIT), ĐHQG TP.HCM. Các bài được dùng trong đồ án:
   - Bài 6: Dữ liệu Audio – Cơ sở lý thuyết và đặc tính kỹ thuật (lấy mẫu, biên độ)
   - Bài 7: Dữ liệu Audio – Lưu trữ và định dạng dữ liệu audio
   - Bài 8: Dữ liệu Audio – Một số bài toán với dữ liệu Audio (spectrogram, Mel)
   - Bài 12: Dữ liệu Video – Tổng quan và một số thông số kỹ thuật (frame rate, độ phân giải)
   - Bài 13: Dữ liệu Video và các bài toán tiền xử lý (shot boundary detection, frame sampling, keyframe)
   - Bài 14: Dữ liệu Video và một số bài toán (video summarization)

**Video summarization và cách đánh giá**

3. Y. Song, J. Vallmitjana, A. Stent, A. Jaimes, "TVSum: Summarizing Web Videos Using Titles," *CVPR*, 2015, pp. 5179–5187.
4. M. Gygli, H. Grabner, H. Riemenschneider, L. Van Gool, "Creating Summaries from User Videos," *ECCV*, 2014, pp. 505–520
   (SumMe).
5. K. Zhang, W.-L. Chao, F. Sha, K. Grauman, "Video Summarization with Long Short-Term Memory," *ECCV*, 2016, pp. 766–782
   (giao thức F-score knapsack 15%).
6. M. Otani, Y. Nakashima, E. Rahtu, J. Heikkilä, "Rethinking the Evaluation of Video Summaries," *CVPR*, 2019, pp. 7596–7604
   (Kendall τ / Spearman ρ).

**Đặc trưng hình ảnh và âm thanh**

7. G. Farnebäck, "Two-Frame Motion Estimation Based on Polynomial Expansion," *SCIA*, 2003, pp. 363–370 (Optical Flow).
8. R. Zabih, J. Miller, K. Mai, "A Feature-Based Algorithm for Detecting and Classifying Scene Breaks," *ACM Multimedia*, 1995,
   pp. 189–200 (ECR).
9. S. Dixon, "Onset Detection Revisited," *DAFx*, 2006, pp. 133–137 (Spectral Flux).

**Thư viện và công cụ**

10. B. McFee et al., "librosa: Audio and Music Signal Analysis in Python," *SciPy*, 2015.
11. F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," *JMLR*, vol. 12, 2011, pp. 2825–2830.
12. G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000.
13. FFmpeg, https://ffmpeg.org
14. Streamlit, https://streamlit.io
