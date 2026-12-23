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
                   └─► Frame 2 fps ─────► Optical Flow · HSV Histogram (Shot Boundary) · ECR ─► S_visual(t) ┘        (top-k theo % + nối)   + keyframe
```

<!-- RESULTS_START -->
### Kết quả trên Olympic Highlights

Tập test là 4 video của giải **World Championships London 2017**, mỗi môn một video (nhảy cao, ném lao, nhảy xa, nhảy
sào). Cả giải được giữ ngoài tập huấn luyện để mô hình không quen trước cách quay của nhà đài này. 16 video còn lại
dùng để huấn luyện; mọi lựa chọn (trọng số `w_a`, so sánh mô hình) làm bằng 4-fold CV lặp 20 lần trên 16 video đó.
Tập test chỉ chấm một lần, với mô hình huấn luyện trên cả 16 video.

| Phương pháp | CV F1 frame | CV F1 lượt thi | CV AP | Test F1 frame | Test F1 lượt thi | Test AP |
|---|---|---|---|---|---|---|
| Ngẫu nhiên | 0.272 | 0.271 | 0.279 | 0.262 | 0.263 | 0.269 |
| Chỉ âm thanh (heuristic) | 0.257 | 0.344 | 0.273 | 0.258 | 0.349 | 0.263 |
| Chỉ hình ảnh (heuristic) | 0.387 | 0.431 | 0.382 | 0.372 | 0.438 | 0.373 |
| Late fusion 0.5/0.5 | 0.348 | 0.418 | 0.342 | 0.352 | 0.464 | 0.359 |
| Learned GBM – chỉ âm thanh | 0.332 ± 0.006 | 0.346 ± 0.016 | 0.337 ± 0.004 | 0.338 | 0.365 | 0.333 |
| **Learned GBM – chỉ hình** | **0.552** ± 0.007 | **0.615** ± 0.016 | **0.598** ± 0.008 | **0.531** | 0.580 | **0.552** |
| Learned Ridge – chỉ hình | 0.459 ± 0.005 | 0.409 ± 0.011 | 0.458 ± 0.006 | 0.401 | 0.433 | 0.449 |
| Learned Ridge – Âm thanh + Hình | 0.458 ± 0.006 | 0.416 ± 0.011 | 0.457 ± 0.007 | 0.414 | 0.380 | 0.449 |
| Learned GBM – Âm thanh + Hình | 0.548 ± 0.007 | 0.603 ± 0.015 | 0.593 ± 0.006 | 0.500 | **0.589** | 0.546 |

± là độ lệch chuẩn giữa 20 lần chia fold. Late fusion với `w_a` chọn bằng CV luôn chọn `w_a = 0`, tức trùng với
"Chỉ hình ảnh".

Cách cắt S(t) thành đoạn cũng chọn bằng CV trên 16 video huấn luyện (`results/olympic_cut_sweep.csv`), giữa hai họ:
top-k (lấy các bước điểm cao nhất, nối khoảng hở, bỏ đoạn ngắn) và **cắt theo đỉnh** (lấy đỉnh cao nhất trước, mỗi
đỉnh một cửa sổ cố định). Kết quả: **cắt theo đỉnh, lấy 7 s trước và 4 s sau đỉnh, hai đỉnh cách nhau ≥ 10 s**.
Vị trí đỉnh của S(t) khác nhau theo môn: trên tập test, đỉnh gần cuối lượt thi ở ném lao và nhảy sào, khoảng giữa ở nhảy
xa, gần đầu ở nhảy cao. Cửa sổ chung này là mức thỏa hiệp cho cả 4 môn.

- Cách cắt chỉ ảnh hưởng F1 theo lượt thi. F1 theo frame chấm mask top-k cùng ngân sách, AP chấm thứ tự điểm.
- CV lồng (mỗi họ chọn tham số trên 3 fold, chấm fold còn lại; `results/olympic_cut_nested_cv.csv`): cắt theo đỉnh
  0.586 so với top-k 0.523 F1 lượt thi (+0.063, Wilcoxon p = 0.006, thắng 12/16 video). Cột CV F1 lượt thi trong bảng
  dùng cách cắt chọn trên chính 16 video đó nên hơi lạc quan; tập test không tham gia việc chọn.
- Cửa sổ cố định dài cỡ một lượt thi nên đoạn ngẫu nhiên cũng hay trùng lượt thi: Ngẫu nhiên đạt 0.27 F1 lượt thi
  (với top-k chỉ 0.002). So sánh vì vậy nên dựa trên khoảng cách tới Ngẫu nhiên, không dựa trên con số tuyệt đối.

- Mô hình học (GBM) vượt rõ heuristic: CV AP 0.59 so với 0.38 (thắng 15/16 video, Wilcoxon p < 10⁻³). Trên tập test
  khoảng cách giữ nguyên (AP 0.55 so với 0.37), GBM có AP cao hơn heuristic ở cả 4 video. Riêng nhảy sào,
  F1 lượt thi của GBM lại thấp hơn (0.475 so với 0.578).
- Âm thanh có thông tin yếu và không bổ sung cho hình ảnh trên điền kinh: heuristic âm thanh ngang ngẫu nhiên (p ≈ 0.6),
  GBM chỉ âm thanh hơn ngẫu nhiên một chút (CV AP 0.337 so với 0.279, p < 0.001), nhưng thêm âm thanh vào GBM không tăng
  điểm (CV AP −0.005, p = 0.67).
- Điểm test thấp hơn CV một chút, trong phạm vi dao động giữa các video. Nhảy cao khó nhất (test AP 0.32), ném lao
  dễ nhất (0.82). Tập test chỉ có 4 video nên dùng để xác nhận, còn so sánh thống kê dựa trên CV.
- Chi tiết: [results/](results/) và biểu đồ trong `results/figures/`.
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
uv run python -m src.pipeline duong_dan_video.mp4 --ratio 0.25
```

(c) Kiểm thử tự động:

```bash
uv run pytest tests -v
```

(d) Tạo video mẫu tổng hợp 60 s (có 2 pha gay cấn ở 15–21 s và 40–46 s). Thư mục `sample_data/` không có trên Git;
lệnh này tạo video cùng `sample_data/ground_truth.json` (nhãn của video mẫu):

```bash
uv run python -m src.synthetic sample_data/synthetic_demo.mp4
```

Dòng lệnh mặc định cắt đoạn như benchmark: lấy các đỉnh S(t) cao nhất, mỗi đỉnh 7 s trước và 4 s sau, hai đỉnh
cách nhau ≥ 10 s, tới khi đủ 25% thời lượng. `--target 90` thay tỷ lệ bằng tổng số giây; `--mode budget` cắt theo ngưỡng (top-k:
không nối đoạn, bỏ đoạn < 4 s), `--mode knapsack` chọn theo shot.

**Web Demo** đi theo ba bước: chọn video → xem các đoạn → tải bản đã ghép.
- Thanh bên:
  - Nguồn video: **Olympic Highlights** (20 video có nhãn, ghi rõ video thuộc tập kiểm tra hay tập huấn luyện),
    **Tải video lên**, hoặc **Video có sẵn** trong `sample_data/` và `data/`.
  - Chọn đoạn dựa trên: **Hình ảnh và âm thanh** (mô hình AI GBM), Chỉ hình ảnh, Chỉ âm thanh.
  - Thời lượng giữ lại (mặc định 25%); nút *Tùy chỉnh cách cắt* chỉnh thời gian lấy trước / sau đỉnh, khoảng cách
    tối thiểu giữa hai đỉnh (mặc định là cách cắt benchmark chọn bằng CV) và mức làm mượt σ.
- Tab **Xem trước**: phát từng đoạn, danh sách đoạn kèm keyframe, dòng thời gian S(t) với các đoạn giữ lại.
- Tab **Đối chiếu lượt thi** (chỉ khi video có nhãn): hai dải **Nhãn gốc** / **Đoạn đã chọn** (xanh = khớp, cam = bỏ
  sót, đỏ = chọn thừa), xem cạnh nhau từng lượt thi với đoạn được chọn, kèm độ chồng lấp (IoU).
- Tab **So sánh cách chọn** (chỉ khi video có nhãn): F1 theo lượt thi, F1 theo khung hình, AP của ba cách chọn và
  baseline ngẫu nhiên trên chính video đó.
- Tab **Hình ảnh và âm thanh**: S_visual, S_audio, các mốc cắt cảnh, **Mel-spectrogram**, từng đặc trưng (RMS, flux,
  optical flow, histogram diff).
- Nút **Ghép … đoạn**: ghép bằng FFmpeg, xem trực tiếp và tải về `.mp4`.

Đặc trưng được cache theo nội dung file, nên khi kéo thanh trượt kết quả cập nhật tức thì.

## 3. Tái lập kết quả đánh giá

Bộ dữ liệu **Olympic Highlights v1.1** (M. Rodrigo, C. Cuevas, N. García – ĐH Bách khoa Madrid), gán nhãn theo
frame với ba loại: **Highlight** (một lượt thi, từ lúc chạy đà tới khi thấy kết quả), **Uncertainty** (dải dung sai 15 frame
trước và 30 frame sau mỗi lượt) và **Not a highlight**.

| Phần | Video | Nội dung |
|---|---|---|
| Huấn luyện, đánh giá chéo | 16 | 4 môn (nhảy cao, ném lao, nhảy xa, nhảy sào) × 4 video, các giải 2015–2025 trừ London 2017 |
| Test | 4 | World Championships London 2017, mỗi môn 1 video (`high_jump_2`, `javelin_2`, `long_jump_3`, `pole_vault_2`) |

Tổng cộng 20 video chung kết điền kinh, 10.2 giờ, 938 lượt thi. Đổi giải giữ lại làm test bằng `--test-competition`.

Metric, tính trên từng video rồi lấy trung bình:

- **P/R/F1 theo frame**: bỏ các frame Uncertainty (giao thức của Olympic Highlights).
- **P/R/F1 theo lượt thi**: mỗi đoạn được chọn ghép với tối đa một lượt thi, đúng khi IoU thời gian ≥ 0.3. Giao thức
  gốc còn yêu cầu đúng tên vận động viên; hệ thống không nhận diện người nên bỏ điều kiện này.
- **AP theo frame** (nhóm bổ sung): đo thứ tự điểm S(t), không phụ thuộc thời lượng được chọn.

Mỗi phương pháp chọn tổng thời lượng bằng tổng thời lượng các lượt thi thật của video.

Đặt file `OlympicHighlights_v1.1.zip` vào `data/raw/`. Bộ dữ liệu chỉ có nhãn và link YouTube; video không được phân phối lại nên phải tải riêng (khoảng 10 giờ video, bản 360p):

```bash
uv run --with yt-dlp python scripts/prepare_data.py --download
uv run python scripts/run_benchmark.py
```

Chạy `prepare_data.py` không có `--download` thì chỉ giải nén. Benchmark ghi đè `results/` và `models/`; lặp lại 4-fold
CV với 20 cách chia fold (đổi bằng `--repeats`). Thư mục `results/` có `olympic_cv_summary.csv`, `olympic_test_summary.csv`,
điểm từng video, điểm từng lần chia fold (`olympic_repeated_cv.csv`) và so sánh theo cặp (`olympic_significance.csv`,
p Wilcoxon).

Số liệu trên video tổng hợp (báo cáo, mục 4.7) tạo lại bằng lệnh dưới, sau khi tạo video mẫu ở bước (d). Ngân sách
bằng tổng thời lượng ground-truth; Audio-only đạt F1 1.000, Video-only 0.958, Multimodal Fusion (0.5/0.5) 1.000:

```bash
uv run python scripts/evaluate_custom.py
```

Nhóm có thể đánh giá thêm trên **video tự gán nhãn** (ví dụ clip bóng đá thật): thêm `"ten_clip.mp4": [[start, end], ...]` vào
`sample_data/ground_truth.json`, chép clip vào `sample_data/`, rồi chạy:

```bash
uv run python scripts/evaluate_custom.py
```

Kết quả lưu vào `results/custom_eval.csv` và `results/figures/custom_eval.png`.

## 4. Cấu trúc thư mục

```
CS232_VideoHighlight/
├── app.py                     # Web Demo Streamlit (logic và các màn hình)
├── pyproject.toml             # Metadata, dependency và nhóm dev cho uv
├── uv.lock                    # Phiên bản dependency đã khóa
├── .python-version            # Python mặc định (3.12)
├── src/
│   ├── audio_analyzer.py      # [A] Nhánh âm thanh: 16 kHz, RMS/dB, STFT, Spectral Flux, dải 1.5–4 kHz, Mel-spectrogram
│   ├── video_analyzer.py      # [B] Nhánh video: frame sampling, Optical Flow, HSV histogram SBD, ECR, keyframe
│   ├── fusion_cutter.py       # [B] Late fusion, chọn theo ngân sách / đỉnh / knapsack, FFmpeg cắt + concat
│   ├── learned_fusion.py      # [A] Mô hình AI (Ridge / Gradient Boosting) học fusion từ nhãn người
│   ├── evaluate.py            # [A] P/R/F1/IoU, nhãn Olympic Highlights, tách test, F1 frame, F1 lượt thi, AP
│   ├── pipeline.py            # Pipeline end-to-end, tham số chọn đoạn, cache, CLI
│   ├── synthetic.py           # Sinh video giả lập có highlight biết trước (test/demo)
│   ├── ui.py                  # CSS và khối HTML của Web Demo
│   └── utils.py               # FFmpeg/ffprobe, chuẩn hóa robust, làm mượt
├── scripts/
│   ├── prepare_data.py        # Giải nén nhãn Olympic Highlights, tải 20 video
│   ├── run_benchmark.py       # CV 16 video, test London 2017 + biểu đồ 300 DPI + mô hình
│   └── evaluate_custom.py     # Đánh giá trên video tự gán nhãn (ground_truth.json)
├── tests/                     # 73 test (pytest)
│   ├── test_pipeline.py       # 12 test end-to-end trên video tổng hợp, cắt theo ngân sách / theo đỉnh
│   ├── test_regressions.py    # 12 test hồi quy: video ngắn, chọn đoạn, knapsack, CLI, web
│   ├── test_readme_commands.py # 4 test: lệnh tạo video mẫu, lệnh đánh giá, phiên bản model, cách cắt đã lưu
│   ├── test_robustness.py     # 16 test: cache hỏng, video hỏng/cụt, upload trùng tên, link ?video=
│   ├── test_app.py            # 7 test Web Demo: chọn video, đối chiếu nhãn, ghép và tải về, tùy chỉnh cách cắt, video không tiếng
│   ├── test_evaluate.py       # 22 test: đọc nhãn, tách test, F1 frame, F1 lượt thi, AP, chia fold, kiểm định
│   └── conftest.py            # Cache riêng cho từng test, hàm dùng chung cho test web
├── models/learned_fusion.joblib
├── results/                   # CSV + figures/ (biểu đồ cho báo cáo)
├── .docs/                     # Chỉ để ở máy, không đưa lên Git
│   ├── BAO_CAO.md             # Báo cáo đồ án
│   ├── VAN_DAP.md             # Hơn 40 câu hỏi ôn vấn đáp kèm đáp án
│   └── PLAN_v1_goc.md         # Kế hoạch ban đầu (lưu lại để đối chiếu)
├── sample_data/               # Video mẫu + ground_truth.json (chỉ để ở máy, tạo bằng src.synthetic)
└── Slide CS232/               # Slide bài giảng của môn (chỉ để ở máy, không đưa lên GitHub)
```

Slide thuyết trình (19 slide, LaTeX Beamer) được lưu riêng ở máy của nhóm, không đưa lên Git.

## 5. Phân công

| | Thành viên A – Đặng Tuấn Thanh (24521617)<br>Âm thanh & Đánh giá | Thành viên B – Đỗ Ngọc Tuấn Kiệt (24520896)<br>Video, Fusion & Demo |
|---|---|---|
| Code | `audio_analyzer.py`, `evaluate.py`, `learned_fusion.py`, `scripts/run_benchmark.py` | `video_analyzer.py`, `fusion_cutter.py`, `pipeline.py`, `app.py` |
| Lý thuyết | Sampling 16 kHz, RMS/dB, STFT, Mel, Spectral Flux; F1 theo frame / lượt thi, AP, cross-validation | HSV, histogram, Bhattacharyya, ECR, Optical Flow; fusion, knapsack, FFmpeg/H.264 |

## 6. Tài liệu tham khảo

- Z.-N. Li, M. S. Drew, *Fundamentals of Multimedia*, Springer, 2014.
- M. Rodrigo, C. Cuevas, N. García, "Automatic Sports Video Summarization with Identity-Aware Highlight Selection,"
  Image and Vision Computing, đang phản biện (bộ dữ liệu Olympic Highlights v1.1).
- G. Farnebäck, "Two-Frame Motion Estimation Based on Polynomial Expansion," SCIA 2003.
- R. Zabih et al., "A Feature-Based Algorithm for Detecting and Classifying Scene Breaks," ACM MM 1995 (ECR).
- B. McFee et al., "librosa: Audio and Music Signal Analysis in Python," SciPy 2015.
