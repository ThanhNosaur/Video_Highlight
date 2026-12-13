# BÁO CÁO ĐỒ ÁN MÔN HỌC CS232 – TÍNH TOÁN ĐA PHƯƠNG TIỆN

## ĐỀ TÀI: TỰ ĐỘNG TẠO VIDEO HIGHLIGHT BẰNG PHÂN TÍCH ĐA PHƯƠNG THỨC ÂM THANH – HÌNH ẢNH

**Trường Đại học Công nghệ Thông tin – ĐHQG TP.HCM · Khoa Khoa học Máy tính**

| | |
|---|---|
| Giảng viên hướng dẫn | ThS. Đỗ Văn Tiến |
| Thành viên A (Âm thanh & Đánh giá) | Đặng Tuấn Thanh – 24521617 |
| Thành viên B (Video, Fusion & Demo) | Đỗ Ngọc Tuấn Kiệt – 24520896 |
| Mã nguồn | https://github.com/ThanhNosaur/Video_Highlight |

---

## Tóm tắt

Đồ án xây dựng hệ thống **tự động tạo video highlight** từ video dài (trận bóng đá, esports, video sự kiện) bằng
cách kết hợp hai dạng dữ liệu đa phương tiện: **âm thanh** và **hình ảnh**.

- **Nhánh âm thanh**: lấy mẫu lại về 16 kHz, rồi tính năng lượng RMS (dB), Spectral Flux trên Mel-spectrogram và
  năng lượng dải 1.5–4 kHz.
- **Nhánh hình ảnh**: lấy mẫu 2 fps, rồi ước lượng chuyển động bằng Optical Flow Farneback (tách chuyển động camera)
  và phát hiện chuyển cảnh bằng khoảng cách histogram HSV và Edge Change Ratio.
- **Hợp nhất**: hai nhánh được kết hợp bằng *late fusion* có trọng số và bằng một **mô hình học máy** (*learned
  fusion*) huấn luyện từ nhãn của con người.
- **Xuất video**: các đoạn được chọn theo đỉnh điểm số hoặc theo bài toán cái túi (knapsack), rồi cắt ghép bằng
  FFmpeg kèm hiệu ứng chuyển đoạn.

Hệ thống được đánh giá định lượng trên benchmark **TVSum** (50 video, 10 thể loại, 20 người chấm mỗi video) theo
đúng giao thức của các công trình Video Summarization. Toàn bộ hệ thống chạy trên CPU laptop và có ứng dụng web
tương tác (Streamlit).

**Kết quả chính trên TVSum** (5-fold cross-validation theo video, lặp lại với 20 cách chia fold; ± là độ lệch chuẩn giữa
các lần chia):
- Điểm do hệ thống chấm tương quan rõ với điểm của con người: heuristic hình ảnh đạt **Kendall τ = 0.090**, mô hình
  Learned Fusion (GBM, âm thanh + hình) đạt **τ = 0.087 ± 0.006**, bằng khoảng **một nửa mức đồng thuận giữa người với
  người** (τ = 0.177). Baseline ngẫu nhiên chỉ đạt τ ≈ 0.
- Với GBM, thêm đặc trưng âm thanh nâng τ từ 0.073 lên 0.087 (**+19%**, Wilcoxon p = 0.028). Với Ridge thì ngược lại, τ
  giảm từ 0.090 xuống 0.082. Lợi ích của âm thanh trên TVSum vì vậy **phụ thuộc vào mô hình**.
- Chưa mô hình học nào vượt được heuristic hình ảnh một cách có ý nghĩa thống kê.

---

## 1. Giới thiệu

### 1.1. Bài toán

Một trận bóng đá kéo dài 90 phút, một trận esports 30–40 phút, một buổi livestream có thể dài hàng giờ, nhưng
người xem thường chỉ muốn xem **vài phút gay cấn nhất**. Việc cắt highlight thủ công tốn nhiều thời gian của
biên tập viên. Bài toán đặt ra:

> **Đầu vào:** một video dài có âm thanh.
> **Đầu ra:** (1) đường cong "độ gay cấn" S(t) theo thời gian; (2) danh sách đoạn highlight [start, end];
> (3) file video highlight `.mp4` đã ghép, kèm keyframe đại diện.

Theo slide [14] của môn học, đây là bài toán **Tóm tắt video (Video Summarization)**: *"tạo ra một video ngắn hơn từ
video dài mà vẫn giữ được những điểm quan trọng nhất của nội dung video gốc"*. Pipeline cơ bản trong slide gồm
phân đoạn video bằng Shot Boundary Detection, chọn keyframe/đoạn quan trọng, tạo tóm tắt và đánh giá. Đồ án hiện
thực đầy đủ pipeline này.

### 1.2. Động lực chọn hướng đa phương thức

Highlight trong video có dấu hiệu ở **cả hai** kênh:

| Dấu hiệu | Kênh | Ví dụ |
|---|---|---|
| Khán giả hò reo, bình luận viên hét | Âm thanh | Bàn thắng, cứu thua |
| Tiếng còi, tiếng va chạm, tiếng nổ kỹ năng | Âm thanh | Phạm lỗi, giao tranh trong game |
| Cầu thủ / nhân vật di chuyển nhanh | Hình ảnh | Phản công, pha đi bóng |
| Chuyển cảnh dồn dập (replay, nhiều góc máy) | Hình ảnh | Sau bàn thắng |

Mỗi kênh đơn lẻ đều có nhiễu. Âm thanh to có thể chỉ là nhạc quảng cáo, còn chuyển động mạnh có thể chỉ là camera
lia theo bóng. Kết hợp hai kênh giúp kênh này bù nhiễu cho kênh kia, đúng tinh thần **multimodal learning** trong
slide [12]. Đồng thời, cách tiếp cận này đáp ứng **Mục tiêu 3** (*tích hợp các dạng dữ liệu vào xây dựng mô hình
AI*) và **Mục tiêu 4** (*xây dựng ứng dụng thực tế*) của môn học.

### 1.3. Đóng góp của đồ án

1. Pipeline đa phương thức hoàn chỉnh, chạy trên CPU: tách audio và lấy mẫu khung hình bằng FFmpeg, trích 9 đặc
   trưng âm thanh/hình ảnh, hợp nhất, chọn đoạn, rồi cắt ghép có fade.
2. Hai chiến lược hợp nhất: **late fusion** (trọng số do người đặt, có preset cho bóng đá, esports, sự kiện) và
   **learned fusion** (Ridge Regression / Gradient Boosting học từ nhãn người).
3. Đánh giá định lượng trên **TVSum** bằng F-score (knapsack 15%) và tương quan thứ hạng Kendall τ / Spearman ρ.
   Các phép so sánh gồm Audio-only, Video-only, Fusion, baseline ngẫu nhiên và mức đồng thuận của con người;
   cùng với ablation từng đặc trưng và phân tích theo thể loại.
4. Ứng dụng web tương tác: biểu đồ độ gay cấn, keyframe, Mel-spectrogram, xuất và tải video highlight.

---

## 2. Cơ sở lý thuyết

### 2.1. Dữ liệu âm thanh số (slide [6]–[8])

**Số hóa âm thanh.** Âm thanh analog là sóng liên tục. Để máy tính xử lý được, tín hiệu được **lấy mẫu**
(sampling) tại các thời điểm cách đều nhau, rồi **lượng tử hóa** (quantization) biên độ về các mức rời rạc, và cuối
cùng **mã hóa** thành chuỗi bit (slide [6]). Theo định lý Nyquist, tần số lấy mẫu *f_s* biểu diễn được các thành
phần tần số tới *f_s/2*.

**Downsampling (slide [7]).** Hệ thống giảm tần số lấy mẫu từ 44.1/48 kHz xuống **16 kHz** và trộn stereo thành
mono. Dữ liệu cần xử lý giảm khoảng 5.5 lần, nhưng vẫn giữ toàn bộ dải 0–8 kHz chứa giọng nói, tiếng hò reo và
tiếng còi. 16 kHz cũng là chuẩn đầu vào của nhận dạng giọng nói (slide [8]).

**Biên độ và năng lượng RMS (slide [6]).** Với khung tín hiệu *x[n]* dài N mẫu:

  RMS = √( (1/N) Σ x[n]² ),  L_dB = 20·log₁₀(RMS)

Biên độ càng lớn thì âm càng to. Thang dB là thang logarit, phù hợp với cảm nhận độ to của tai người.

**Miền tần số – STFT – Spectrogram (slide [8]).** Biến đổi Fourier thời gian ngắn chia tín hiệu thành các khung
chồng lấp (cửa sổ Hann), rồi lấy FFT từng khung:

  X(m, k) = Σₙ x[n + mH] · w[n] · e^(−j2πkn/N)

Hệ thống dùng N = 1024 mẫu (64 ms) và H = 256 mẫu (16 ms). |X(m,k)|² là **spectrogram**: cường độ của từng tần số
theo thời gian.

**Mel-spectrogram (slide [8]).** Trục tần số được gộp thành 64 dải theo thang Mel, mel(f) = 2595·log₁₀(1 + f/700),
để mô phỏng cách tai người cảm nhận cao độ.

**Spectral Flux.** Đo mức *tăng* năng lượng phổ giữa hai khung liên tiếp trên log-Mel-spectrogram:

  SF(m) = (1/B) Σ_b max(0, S_dB(b, m) − S_dB(b, m−1))

SF lớn nghĩa là âm thanh biến đổi đột ngột, như khán giả bùng nổ, tiếng còi hay tiếng sút bóng.

### 2.2. Dữ liệu ảnh và video (slide [9]–[14])

**Video và frame rate (slide [12]).** Video là dãy frame trình chiếu liên tục, thường 24–30 fps. Hệ thống áp dụng
**Uniform Frame Sampling** (slide [13]), chỉ lấy 2 frame/giây và thu nhỏ về chiều ngang 320 px. Số pixel cần xử
lý giảm khoảng 200 lần so với video 1080p 30 fps.

**Không gian màu HSV và histogram màu.** HSV tách sắc độ (Hue), độ bão hòa (Saturation) khỏi độ sáng (Value).
Histogram 2 chiều H×S (16×16 bin, chuẩn hóa tổng = 1) mô tả phân bố màu của frame và ít nhạy với thay đổi ánh sáng.

**Shot Boundary Detection – Histogram Difference (slide [13]).** Pipeline trong slide gồm: (1) chia video thành
frame, (2) tính đặc trưng, (3) tính khoảng cách giữa frame kế tiếp, (4) ngưỡng hóa. Hệ thống dùng **khoảng cách
Bhattacharyya** giữa hai histogram:

  d_B(H₁, H₂) = √( 1 − Σᵢ √(H₁(i)·H₂(i)) )

Một bước được coi là *hard cut* khi d_B ≥ 0.45 **và** là cực đại cục bộ.

**Edge Change Ratio – ECR (slide [13]).** Hệ thống phát hiện biên bằng Canny trên hai frame, giãn biên (dilate) để
chịu được chuyển động nhỏ, rồi tính tỷ lệ biên mới xuất hiện (ρ_in) và biên biến mất (ρ_out):

  ECR = max(ρ_in, ρ_out)

**Optical Flow (slide [13]).** Ước lượng vector dịch chuyển (u, v) cho mọi pixel giữa hai frame. Thuật toán
**Farnebäck** (2003) xấp xỉ lân cận mỗi pixel bằng đa thức bậc hai và giải độ dịch chuyển trên kim tự tháp ảnh
3 tầng. Hệ thống tách:
- *chuyển động camera* = độ lớn của vector median toàn ảnh (camera lia/zoom làm mọi pixel dịch cùng hướng);
- *chuyển động vật thể* = trung bình ‖flow − median‖.

**Keyframe Selection – Middle frame (slide [13]).** Frame ở giữa mỗi đoạn được chọn làm ảnh đại diện.

### 2.3. Nén và định dạng (slide [7], [12])

Video highlight được mã hóa **H.264/AVC** (nén mất dữ liệu: dự đoán trong ảnh, bù chuyển động giữa các frame
I/P/B, CRF = 23) và **AAC** 128 kbps cho âm thanh. AAC là định dạng nén mất dữ liệu dựa trên mô hình tâm lý âm học,
được YouTube sử dụng (slide [7]). Video được đóng gói MP4 với cờ `+faststart` để phát được ngay trên web.

### 2.4. Bài toán cái túi 0/1 (Knapsack)

Cho n shot, mỗi shot có độ dài wᵢ và giá trị vᵢ (tổng điểm quan trọng). Cần chọn tập shot sao cho Σvᵢ lớn nhất
với ràng buộc Σwᵢ ≤ C, trong đó C = 15% độ dài video. Bài toán được giải bằng quy hoạch động với độ phức tạp
O(n·C). Đây là cách tạo tóm tắt chuẩn trên TVSum/SumMe (Zhang et al., 2016).

---

## 3. Phương pháp đề xuất

### 3.1. Kiến trúc tổng thể

```
                 ┌──────────── Nhánh Âm thanh (Thành viên A) ───────────────┐
Video ─► FFmpeg ─┤ 16 kHz mono ─► STFT ─► RMS(dB), loud-contrast, Spectral   │──► S_audio(t) ─┐
 (.mp4)          │                        Flux (log-Mel), năng lượng 1.5–4kHz│                │
                 └──────────────────────────────────────────────────────────┘                ├─► Fusion ─► S(t)
                 ┌──────────── Nhánh Video (Thành viên B) ───────────────────┐                │   (late / learned)
                 │ 2 fps, 320 px ─► Optical Flow (camera / vật thể),          │──► S_visual(t)─┘       │
                 │                 HSV histogram diff, ECR, mật độ cắt cảnh   │                        ▼
                 └──────────────────────────────────────────────────────────┘    Chọn đoạn (đỉnh / knapsack)
                                                                                         │
                                                         Keyframe ◄──────────────────────┤
                                                                                         ▼
                                                                FFmpeg cắt + fade + concat ─► highlight.mp4
```

Mọi đặc trưng được tính trên **một trục thời gian chung, bước 0.5 s**. Bước này khớp với tần số lấy mẫu frame
(2 fps), nên hai modality được đồng bộ tự nhiên.

### 3.2. Nhánh Âm thanh (`src/audio_analyzer.py`)

1. **Tách audio**: `ffmpeg -i video -vn -ac 1 -ar 16000 -f f32le -`. Dữ liệu được đọc trực tiếp qua pipe thành
   mảng float32, không ghi file tạm.
2. **Đặc trưng khung (16 ms)**: RMS; Spectral Flux trên log-Mel (64 dải); tỷ lệ năng lượng 1.5–4 kHz trên tổng
   năng lượng.
3. **Gộp theo bước 0.5 s** (trung bình), rồi tính 4 đặc trưng cuối:
   - `loudness`: âm lượng dB;
   - `loud_contrast`: âm lượng dB trừ median trượt 60 s, cắt phần âm. Đặc trưng này đo độ **vọt** so với nền và bỏ
     qua tiếng bình luận đều đều;
   - `flux`: Spectral Flux;
   - `hf_energy`: tỷ lệ năng lượng tần cao × độ to (tránh nhiễu lúc im lặng).
4. **Chuẩn hóa robust**: cắt ở phân vị 2% và 98% rồi đưa về [0, 1], để vài tiếng "bụp" micro không làm méo thang đo.
5. S_audio = 0.3·loudness + 0.3·loud_contrast + 0.2·flux + 0.2·hf_energy.

### 3.3. Nhánh Video (`src/video_analyzer.py`)

1. **Frame sampling**: `ffmpeg -vf fps=2,scale=320:-2 -f rawvideo -pix_fmt bgr24 -`, đọc qua pipe.
2. Với mỗi cặp frame (i, i+1), tính:
   - Optical Flow Farnebäck trên ảnh xám đã làm mờ Gaussian 3×3, cho ra chuyển động tổng, chuyển động camera và
     chuyển động vật thể;
   - khoảng cách Bhattacharyya giữa hai histogram H×S;
   - ECR trên biên Canny (ngưỡng 80/160).
3. **Shot Boundary Detection**: phát hiện cut khi d_B ≥ 0.45 và là cực đại cục bộ. Tại các bước có cut, optical
   flow được **nội suy** từ hai bước lân cận, vì flow giữa hai cảnh khác nhau không có ý nghĩa.
4. **Mật độ chuyển cảnh**: số cut trong cửa sổ ±3 s, bão hòa ở 3 cut.
5. S_visual = 0.40·chuyển động vật thể + 0.15·chuyển động camera + 0.30·mật độ cắt + 0.15·histogram diff.

### 3.4. Hợp nhất đa phương thức

**(a) Late fusion – kết hợp ở mức điểm số** (`src/fusion_cutter.py`):

  S(t) = Norm( G_σ * ( w_a · S_audio(t) + w_v · S_visual(t) ) ),  w_a + w_v = 1, σ = 1.5 s

Nếu video không có âm thanh, hệ thống tự động đặt w_a = 0. Các preset đi kèm:

| Preset | w_a | w_v | Lùi trước đỉnh | Kéo sau đỉnh | Lý do |
|---|---|---|---|---|---|
| Bóng đá | 0.65 | 0.35 | 8 s | 6 s | Tiếng khán giả là tín hiệu mạnh nhất; cần thấy pha dàn xếp trước bàn thắng |
| Esports | 0.50 | 0.50 | 6 s | 4 s | Giao tranh vừa ồn vừa nhiều hiệu ứng chuyển động |
| Sự kiện / Vlog | 0.30 | 0.70 | 3 s | 3 s | Video đời thường thường có nhạc nền đều; hình ảnh đáng tin hơn (kết luận từ TVSum) |

**(b) Learned fusion – kết hợp ở mức đặc trưng** (`src/learned_fusion.py`): mỗi bước 0.5 s được biểu diễn bởi
vector 27 chiều, gồm 9 đặc trưng gốc (4 âm thanh, 5 hình ảnh) và hai phiên bản làm mượt Gaussian của chúng ở
thang 2 s và 8 s (ngữ cảnh thời gian ngắn và dài). Nhãn huấn luyện là **thứ hạng (percentile)** của điểm quan trọng
trung bình của 20 người trong từng video. Dùng thứ hạng vì mỗi video và mỗi người chấm dùng thang 1–5 khác nhau, còn
điều cần học là *đoạn nào quan trọng hơn đoạn nào*. Hai mô hình được thử:
- **Ridge Regression** (α = 10, có chuẩn hóa StandardScaler): mô hình tuyến tính, hệ số giải thích được;
- **HistGradientBoostingRegressor** (150 cây, độ sâu 3, learning rate 0.05, mỗi lá ≥ 200 mẫu): học được tương tác
  phi tuyến giữa hai modality, ví dụ "to **và** nhiều chuyển động". Mô hình được regularize mạnh vì chỉ có 50 video;
  các siêu tham số này được chọn bằng 5-fold CV trên chính TVSum, nên kết quả của GBM có thể hơi lạc quan.

### 3.5. Chọn đoạn highlight

- **Theo đỉnh** (dùng cho demo thể thao): `scipy.signal.find_peaks` tìm các đỉnh của S(t) với khoảng cách tối
  thiểu giữa hai đỉnh và độ nổi bật (prominence) ≥ 0.05. Hệ thống duyệt các đỉnh từ cao xuống thấp, mở rộng mỗi
  đỉnh thành [t − pre, t + post], gộp các đoạn chồng lấp, và dừng khi đạt thời lượng mục tiêu. Đỉnh có điểm thấp
  hơn ngưỡng tối thiểu bị bỏ. Tổng thời lượng không vượt quá 115% mục tiêu; nếu riêng một pha đã dài hơn mức đó thì
  pre và post được thu hẹp theo cùng tỷ lệ.
- **Knapsack theo shot** (giao thức TVSum): mỗi shot lấy từ Shot Boundary Detection, shot dài hơn 6 s được chia
  đều. Hệ thống chọn tập shot tối ưu với ngân sách 15%. Trong ứng dụng, với video ngắn có ngân sách dưới 6 s, shot
  được chia nhỏ hơn để luôn vừa ngân sách.

### 3.6. Xuất video (FFmpeg)

Với mỗi đoạn, hệ thống chạy `ffmpeg -ss start -i video -t dur` (seek nhanh), **encode lại** H.264 (CRF 23,
preset veryfast) và AAC 128 kbps để cắt chính xác tới từng frame (nếu dùng `-c copy` thì chỉ cắt được tại
I-frame), kèm `fade`/`afade` 0.4 s ở đầu và cuối. Các đoạn sau đó được nối bằng *concat demuxer* `-c copy`, không
encode lần hai.

---

## 4. Thực nghiệm

### 4.1. Dữ liệu

**TVSum50** (Song et al., CVPR 2015) gồm 50 video YouTube (giấy phép Creative Commons), tổng thời lượng **3 giờ 30 phút**
(mỗi video dài 1.6–10.8 phút), chia đều 10 thể loại:

| Mã | Thể loại | Mã | Thể loại |
|---|---|---|---|
| VT | Thay lốp xe | PK | Parkour |
| VU | Kéo xe bị sa lầy | PR | Diễu hành |
| GA | Chải lông thú cưng | FM | Flash mob |
| MS | Làm sandwich | BK | Nuôi ong |
| BT | Biểu diễn xe đạp mạo hiểm | DS | Dog show |

Mỗi video được **20 người** chấm điểm quan trọng (1–5) cho từng đoạn 2 giây, tổng cộng 1000 lượt chấm. Tất cả 50
video đều có âm thanh (AAC 44.1 kHz).

Hệ thống còn được kiểm thử trên **video tổng hợp** có highlight biết trước (`src/synthetic.py`), dùng cho kiểm thử
tự động và minh họa giao thức đánh giá trên video tự gán nhãn.

### 4.2. Giao thức đánh giá

- **F-score (knapsack 15%)**: tóm tắt của máy và tóm tắt của mỗi người đều được tạo bằng knapsack 15% trên **cùng
  một tập shot**. Hệ thống tính F1 giữa tóm tắt máy và từng người, rồi lấy trung bình trên 20 người (Zhang et al.,
  2016). Tập shot lấy từ bộ Shot Boundary Detection của nhóm (shot dài hơn 6 s được chia đều), không phải KTS như
  các bài báo, nên F1 chỉ dùng để **so sánh giữa các phương pháp trong đồ án**.
- **Kendall τ và Spearman ρ** (Otani et al., CVPR 2019): đo tương quan thứ hạng giữa điểm dự đoán và điểm của từng
  người trên trục thời gian 0.5 s, rồi lấy trung bình. Hai chỉ số này không phụ thuộc cách chia shot và phản ánh
  trực tiếp chất lượng hàm chấm điểm. Otani et al. chỉ ra rằng F-score knapsack cho điểm ngẫu nhiên khá cao (xem
  dòng *Random* bên dưới).
- **Mức đồng thuận của con người (Human)**: lần lượt coi mỗi người là "mô hình" và so với 19 người còn lại (leave-one-out).
- **Cross-validation 5-fold theo video, phân tầng theo thể loại**: mỗi fold có đúng 1 video mỗi thể loại, nên video
  test **không bao giờ** xuất hiện khi huấn luyện. Trọng số w_a của late fusion ("tuned-CV") được chọn trên 4 fold
  train rồi đánh giá trên fold còn lại.
- **Lặp lại với 20 cách chia fold** (kèm seed khác nhau của GBM): với 50 video, một lần chia duy nhất có thể may hoặc
  rủi. Ví dụ τ của GBM âm thanh + hình dao động từ 0.074 đến 0.098 tùy cách chia. Báo cáo dùng trung bình ± độ lệch
  chuẩn giữa 20 lần.
- **Kiểm định theo cặp**: điểm mỗi video được lấy trung bình qua 20 lần chia, rồi so hai phương pháp trên cùng 50 video
  bằng Wilcoxon signed-rank và khoảng tin cậy 95% (bootstrap theo video). Kết quả ở `results/tvsum_significance.csv`.

**Kiểm chứng cài đặt:** mức đồng thuận con người đo được là **τ = 0.177, ρ = 0.207**. Con số này trùng với giá trị
Otani et al. công bố (τ = 0.177, ρ = 0.204), cho thấy cài đặt giao thức đánh giá là đúng.

### 4.3. Kết quả chính

Bảng 1. Kết quả trung bình trên 50 video TVSum. Với các phương pháp cần huấn luyện hoặc chọn tham số, ± là độ lệch chuẩn
giữa 20 lần chia fold; các phương pháp còn lại không phụ thuộc cách chia.

| Nhóm | Phương pháp | F1 (%) | Kendall τ | Spearman ρ |
|---|---|---|---|---|
| Baseline | Ngẫu nhiên (trung bình 10 lần) | 15.3 | −0.001 | −0.002 |
| Âm thanh | Audio-only (heuristic) | 15.3 | 0.015 | 0.019 |
| Hình ảnh | Video-only (heuristic) | **21.0** | **0.090** | 0.119 |
| Đa phương thức | Late fusion w_a = 0.5 | 20.9 | 0.081 | 0.108 |
| Đa phương thức | Late fusion, w_a chọn bằng CV | **21.0** ± 0.2 | 0.088 ± 0.001 | 0.117 ± 0.002 |
| Âm thanh | Learned GBM – chỉ đặc trưng âm thanh | 14.4 ± 0.7 | 0.004 ± 0.007 | 0.005 ± 0.009 |
| Hình ảnh | Learned GBM – chỉ đặc trưng hình | 17.8 ± 0.5 | 0.073 ± 0.006 | 0.097 ± 0.008 |
| Hình ảnh | Learned Ridge – chỉ đặc trưng hình | 20.3 ± 0.6 | **0.090** ± 0.005 | **0.120** ± 0.006 |
| Đa phương thức | Learned Ridge – Âm thanh + Hình | 19.6 ± 0.4 | 0.082 ± 0.006 | 0.109 ± 0.009 |
| Đa phương thức | Learned GBM – Âm thanh + Hình | 18.7 ± 0.6 | 0.087 ± 0.006 | 0.116 ± 0.008 |
| Tham chiếu | Con người (leave-one-out) | 25.5 | 0.177 | 0.207 |

Bảng 2. So sánh theo cặp trên Kendall τ (hiệu A − B, 50 video).

| A | B | Hiệu τ | KTC 95% | p (Wilcoxon) | A thắng (video) | A thắng (lần chia) |
|---|---|---|---|---|---|---|
| Video-only (heuristic) | Ngẫu nhiên | +0.091 | [0.061, 0.121] | < 10⁻⁶ | 39/50 | – |
| GBM âm thanh + hình | GBM chỉ hình | +0.014 | [0.002, 0.027] | 0.028 | 28/50 | 19/20 |
| Ridge âm thanh + hình | Ridge chỉ hình | −0.008 | [−0.017, 0.003] | 0.042 | 19/50 | 0/20 |
| GBM âm thanh + hình | Video-only (heuristic) | −0.002 | [−0.020, 0.014] | 1.00 | 25/50 | – |
| GBM âm thanh + hình | Ridge chỉ hình | −0.003 | [−0.019, 0.012] | 0.67 | 29/50 | 7/20 |
| GBM âm thanh + hình | Chỉ chuyển động vật thể | −0.014 | [−0.032, 0.005] | 0.23 | 23/50 | – |

Để tham khảo, Otani et al. (2019) báo cáo trên TVSum: dppLSTM τ = 0.042 / ρ = 0.055 và DR-DSN τ = 0.020 /
ρ = 0.026. Điều kiện đo không hoàn toàn giống (bài báo đo theo frame), nên đây chỉ là mốc so sánh tương đối.

![Kendall τ theo phương pháp](../results/figures/fig2_methods_kendall.png)

![F1 theo phương pháp](../results/figures/fig1_methods_f1.png)

**Nhận xét:**

1. **Mọi phương pháp dùng hình ảnh đều vượt xa ngẫu nhiên.** Ví dụ Video-only heuristic có τ = 0.090 so với
   −0.001 của ngẫu nhiên (Wilcoxon theo cặp trên 50 video, p < 10⁻⁶). Hệ thống đạt khoảng **một nửa mức đồng thuận giữa
   người với người** (0.087–0.090 so với 0.177), trong khi chỉ dùng đặc trưng thủ công và chạy trên CPU.
2. **F-score knapsack ít phân biệt**: điểm ngẫu nhiên đã đạt F1 = 15.3%, và khoảng cách giữa các phương pháp chỉ
   vài điểm phần trăm. Kết quả này khớp với nhận định của Otani et al., nên nhóm dùng τ/ρ làm chỉ số chính.
3. **Âm thanh đơn lẻ yếu trên TVSum** (τ = 0.015). TVSum là video do người dùng tự quay, thường có nhạc nền hoặc
   lời thuyết minh đều đều, và không có tiếng khán giả như video thể thao.
4. **Late fusion cộng điểm âm thanh không giúp ích trên TVSum.** Đường quét trọng số (Hình 3) cho thấy τ gần như
   không đổi khi w_a ≤ 0.3, rồi giảm dần khi w_a tăng. Đây là lý do preset *Sự kiện / Vlog* dùng w_a = 0.3.
5. **Lợi ích của âm thanh phụ thuộc vào mô hình.** Với GBM, thêm đặc trưng âm thanh nâng τ từ 0.073 lên 0.087 (+19%,
   p = 0.028), đúng hướng ở 19/20 lần chia và cả 10/10 thể loại, dù ở vài thể loại mức tăng rất nhỏ. Với Ridge, thêm âm
   thanh lại **giảm** τ từ 0.090 xuống 0.082 (p = 0.042, cả 20/20 lần chia). Một cách giải thích hợp lý (nhóm chưa kiểm
   chứng riêng) là âm thanh chỉ có ích khi xét **cùng** hình ảnh: GBM học được tương tác phi tuyến, mô hình tuyến tính
   thì không. Âm thanh đứng một mình gần
   như vô dụng (τ = 0.004). Các giá trị p ở đây gần ngưỡng 0.05 và chưa hiệu chỉnh cho nhiều phép so sánh, nên chỉ nên
   xem là bằng chứng ở mức vừa phải.
6. **Chưa mô hình học nào vượt heuristic hình ảnh.** GBM âm thanh + hình (τ = 0.087) tương đương Video-only heuristic
   (0.090; p = 1.00), còn F1 thấp hơn (18.7% so với 21.0%, p = 0.047). Riêng đặc trưng chuyển động vật thể đã đạt
   τ = 0.101 (Bảng 3). Với chỉ 50 video huấn luyện, mô hình học mới ngang bằng thiết kế thủ công tốt; cần thêm dữ liệu
   để biết học máy có lợi hơn hay không.

![Quét trọng số late fusion](../results/figures/fig3_weight_sweep.png)

### 4.4. Phân tích theo thể loại

![Kendall τ theo thể loại](../results/figures/fig4_per_category.png)

- **Âm thanh có ích** ở *Flash mob* (heuristic audio τ = 0.046 trong khi video chỉ −0.008: khoảnh khắc nhạc nổi
  lên là lúc màn nhảy bắt đầu), *Diễu hành* và *Parkour* (tiếng đám đông, tiếng va chạm).
- **Âm thanh gây hại** ở video hướng dẫn: *Làm sandwich* (τ = −0.072) và *Thay lốp xe* (−0.055). Người quay nói
  liên tục, nên âm lượng to không trùng với lúc có hành động quan trọng.
- Chuyển động mạnh trong *Xe đạp mạo hiểm* và *Nuôi ong* giúp nhánh hình đạt τ ≈ 0.14–0.19, gần mức con người
  (0.17–0.21).

Kết luận cho bài toán highlight thể thao: trọng số âm thanh **phải phụ thuộc thể loại**. Đó là lý do hệ thống có
preset riêng: bóng đá dùng w_a = 0.65 vì tiếng khán giả là tín hiệu mạnh nhất, còn vlog/sự kiện dùng w_a = 0.3.

### 4.5. Đóng góp của từng đặc trưng (ablation)

![Ablation đặc trưng](../results/figures/fig5_feature_ablation.png)

Bảng 3. Dùng riêng từng đặc trưng (đã làm mượt) làm điểm số.

| Đặc trưng | Modality | F1 (%) | Kendall τ |
|---|---|---|---|
| Chuyển động vật thể (optical flow − median) | Hình | 21.0 | **0.101** |
| Chuyển động camera (median flow) | Hình | 19.8 | 0.085 |
| Edge Change Ratio | Hình | 19.2 | 0.078 |
| Khoảng cách histogram HSV | Hình | 19.9 | 0.068 |
| Năng lượng 1.5–4 kHz | Âm thanh | 16.6 | 0.025 |
| Mật độ chuyển cảnh | Hình | 18.1 | 0.025 |
| Âm lượng (dB) | Âm thanh | 15.3 | 0.019 |
| Độ vọt âm lượng | Âm thanh | 15.9 | 0.002 |
| Spectral flux | Âm thanh | 13.8 | −0.001 |

- Việc **tách chuyển động camera khỏi chuyển động vật thể** có giá trị: chuyển động vật thể là đặc trưng đơn lẻ
  mạnh nhất (0.101), mạnh hơn chuyển động camera (0.085).
- **Mật độ chuyển cảnh** yếu trên TVSum (0.025) vì video người dùng tự quay ít cắt cảnh. Ngược lại, đặc trưng này
  được thiết kế cho truyền hình thể thao, nơi replay và cắt cảnh dồn dập sau bàn thắng.
- Trong các đặc trưng âm thanh, **năng lượng 1.5–4 kHz** (dải hò reo, huýt sáo) mang nhiều thông tin nhất.

### 4.6. Ví dụ trực quan

![Ví dụ đường thời gian](../results/figures/fig6_timeline_example.png)

Hình 6 minh họa video *Killer Bees* (thể loại Nuôi ong). Đây là video có τ cao nhất, được chọn để minh họa, nên không đại diện cho mức trung bình. Phần trên là các điểm thô S_audio và S_visual, phần dưới
là dự đoán của mô hình (khi video này nằm ở fold test) so với điểm trung bình của 20 người. Mô hình bám đúng các
vùng quan trọng ở giây 45–55, 75, 85–90 và 100–115, và đúng vùng ít quan trọng ở giây 125–130.

### 4.7. Kiểm thử trên video tổng hợp

Video 60 s có hai pha gay cấn biết trước (15–21 s và 40–46 s). Mỗi pha có vật thể chuyển động nhanh, cắt cảnh mỗi
giây và tiếng ồn dải 1.5–4 kHz. Với preset *Sự kiện* và thời lượng mục tiêu 12 s, hệ thống tìm đúng cả hai pha:
**Precision 0.95, Recall 0.97, F1 0.96, IoU 0.92** (`scripts/evaluate_custom.py --preset event`). Bộ 45 test tự động
(`pytest tests`) kiểm tra:
- điểm âm thanh và điểm hình đều cao hơn hơn 2 lần trong đoạn highlight;
- bộ phát hiện chuyển cảnh bắt được ít nhất 4 lần cắt;
- IoU của đoạn được chọn ≥ 0.6;
- file `.mp4` xuất ra hợp lệ và có tiếng;
- knapsack tối ưu trên ví dụ nhỏ;
- các shot phủ kín video;
- các trường hợp biên: video ngắn từ 1 giây, đỉnh ở đầu/cuối video, điểm phẳng, ngân sách nhỏ, giao diện web không
  hiển thị video đã xuất khi các đoạn được chọn đã thay đổi;
- lệnh tạo video mẫu khớp ground truth và mô hình khớp phiên bản scikit-learn đã cài;
- đầu vào bất thường: cache hỏng được tính lại, video hỏng hoặc tải thiếu được cảnh báo, hai file tải lên trùng tên
  không bị nhầm lẫn;
- cách chia fold lặp lại và kiểm định theo cặp dùng trong benchmark.

### 4.8. Tốc độ xử lý (CPU, không GPU)

Máy thử nghiệm là laptop Intel Core i7-13650HX (14 nhân, 20 luồng), Windows 11.

| Hạng mục | Kết quả |
|---|---|
| Trích đặc trưng toàn bộ TVSum (210 phút video), 6 tiến trình song song | **83 s** |
| Tốc độ của mỗi tiến trình (khi chạy 6 tiến trình song song) | ≈ **19–35× thời gian thực**, trung bình 28× (video 10 phút ≈ 20–30 s); mỗi tiến trình dùng tối đa 2 luồng OpenCV |
| Tỷ lệ thời gian: nhánh âm thanh / nhánh hình | ≈ 10% / 90% (optical flow tốn nhất) |
| Chọn đoạn khi kéo thanh trượt (đặc trưng đã cache) | vài mili giây |
| Cắt ghép FFmpeg highlight 48 s từ video 3.6 phút | ≈ 3 s (đo trên laptop 12 luồng) |
| Huấn luyện Learned Fusion (≈ 25 000 mẫu × 27 chiều) | vài giây |

---

## 5. Ứng dụng Web Demo

Ứng dụng viết bằng **Streamlit**, cài môi trường bằng `uv sync --locked` và khởi chạy bằng `uv run streamlit run app.py`.

- **Thanh bên**: tải video hoặc chọn video có sẵn; chọn preset; chọn cách chấm điểm (late fusion hoặc mô hình AI
  học từ TVSum); thanh trượt cho w_a, thời lượng mục tiêu, lùi/kéo biên, khoảng cách giữa hai pha, ngưỡng điểm, σ;
  chọn chiến lược đỉnh hoặc knapsack.
- **Thông tin video**: thời lượng, độ phân giải, fps, codec và tần số lấy mẫu audio, dung lượng.
- **Tab "Biểu đồ độ gay cấn"**: biểu đồ Plotly tương tác với ba đường S_audio, S_visual, S(t); vùng tô là các
  đoạn được chọn, kèm thứ hạng từng pha.
- **Tab "Highlight"**: bảng mốc thời gian; lưới keyframe; nút *Cắt & ghép bằng FFmpeg*, trình phát video và nút
  tải `.mp4`.
- **Tab "Đặc trưng chi tiết"**: 6 chuỗi đặc trưng (RMS dB, flux, tần cao, chuyển động vật thể, chuyển động camera,
  histogram diff kèm mốc cắt cảnh) và **Mel-spectrogram** dạng heatmap.
- **Tab "Cách hoạt động"**: bảng liên hệ từng bước của hệ thống với slide của môn học.

Kết quả phân tích được **cache** theo dấu vân tay nội dung file (SHA-1 của phần đầu, phần cuối và kích thước), nên
khi kéo thanh trượt chỉ phần chọn đoạn (vài mili giây) được chạy lại.

---

## 6. Kết luận và hướng phát triển

### 6.1. Kết luận

Đồ án đã xây dựng hoàn chỉnh một hệ thống **tự động tạo video highlight đa phương thức**:

1. Đã vận dụng xuyên suốt kiến thức của môn học:
   - âm thanh: sampling 16 kHz, RMS/dB, STFT, Mel-spectrogram, Spectral Flux;
   - ảnh: không gian màu HSV, histogram, biên Canny;
   - video: frame sampling, Shot Boundary Detection bằng Histogram Difference và ECR, Optical Flow, Keyframe
     Selection, Video Summarization;
   - nén: H.264, AAC, FFmpeg.
2. Đã tích hợp hai dạng dữ liệu vào **mô hình AI** (Learned Fusion) và đánh giá nghiêm túc trên benchmark chuẩn
   **TVSum** theo giao thức của các bài báo, với cross-validation theo video lặp lại 20 lần và kiểm định thống kê.
3. Kết quả: hệ thống đạt **Kendall τ ≈ 0.09** (khoảng một nửa mức đồng thuận giữa người với người), vượt xa baseline
   ngẫu nhiên. Thêm âm thanh giúp mô hình GBM (τ +19%, p = 0.028) nhưng không giúp Ridge, và chưa mô hình học nào vượt
   heuristic hình ảnh. Toàn bộ chạy trên CPU laptop, nhanh khoảng 19–35 lần thời gian thực với một tiến trình.
4. Đã có ứng dụng web tương tác dùng được ngay, với preset cho bóng đá, esports và sự kiện.

### 6.2. Hạn chế

- **Không hiểu ngữ nghĩa:** hệ thống không phân biệt được bàn thắng với pha bỏ lỡ, hay tiếng hò reo với nhạc quảng
  cáo.
- **Trọng số âm thanh phụ thuộc thể loại:** trên video hướng dẫn, âm thanh có thể gây hại, nên người dùng phải chọn
  preset đúng.
- **Thiếu benchmark thể thao có nhãn:** TVSum không có bóng đá hay esports, nên preset bóng đá được đặt theo phân
  tích miền chứ chưa được đánh giá định lượng trên dữ liệu thể thao lớn.
- **Tập shot khác giao thức gốc:** shot dùng cho knapsack lấy từ bộ SBD của nhóm chứ không phải KTS, nên F1 không
  so trực tiếp với số trong các bài báo.

### 6.3. Hướng phát triển

1. **Nhãn ngữ nghĩa cho âm thanh:** dùng mô hình phân loại âm thanh pretrained (YAMNet/PANNs, 521 lớp AudioSet như
   *cheering*, *applause*, *whistle*) để phân biệt tiếng hò reo với nhạc nền.
2. **Đặc trưng hình ảnh sâu:** dùng embedding CLIP hoặc nhận dạng hành động (slide [14]) để hiểu nội dung, ví dụ
   "cầu thủ ăn mừng" hay "bóng vào lưới".
3. **Video Text Spotting (slide [14]):** đọc bảng tỷ số bằng OCR; khi tỷ số thay đổi thì chắc chắn có bàn thắng.
4. **Gán nhãn một bộ nhỏ video thể thao** (`sample_data/ground_truth.json`) để tinh chỉnh preset bằng số liệu.
5. **Xử lý thời gian thực** cho livestream: cửa sổ trượt cùng ngưỡng thích nghi.

---

## 7. Phân công công việc

| Hạng mục | Thành viên A – Âm thanh & Đánh giá | Thành viên B – Video, Fusion & Demo |
|---|---|---|
| Mã nguồn | `audio_analyzer.py`, `evaluate.py`, `learned_fusion.py`, `scripts/run_benchmark.py`, `scripts/evaluate_custom.py` | `video_analyzer.py`, `fusion_cutter.py`, `pipeline.py`, `app.py`, `synthetic.py`, `tests/` |
| Lý thuyết | Sampling/Downsampling, RMS/dB, STFT, Mel, Spectral Flux; TVSum, F-score, Kendall τ, cross-validation, Ridge/GBM | HSV, histogram, Bhattacharyya, Canny/ECR, Optical Flow, SBD, keyframe; late fusion, knapsack, FFmpeg/H.264/AAC |
| Báo cáo | Mục 2.1, 3.2, 3.4(b), 4 | Mục 2.2–2.4, 3.1, 3.3, 3.4(a), 3.5–3.6, 5 |
| Mức đóng góp | 50% | 50% |

---

## Tài liệu tham khảo

1. Z.-N. Li, M. S. Drew, J. Liu. *Fundamentals of Multimedia*, 2nd ed. Springer, 2014.
2. Slide bài giảng CS232 – Tính toán Đa phương tiện, Khoa KHMT, Trường ĐH CNTT – ĐHQG TP.HCM.
3. Y. Song, J. Vallmitjana, A. Stent, A. Jaimes. "TVSum: Summarizing Web Videos Using Titles." *CVPR*, 2015.
4. K. Zhang, W.-L. Chao, F. Sha, K. Grauman. "Video Summarization with Long Short-Term Memory." *ECCV*, 2016.
5. M. Otani, Y. Nakashima, E. Rahtu, J. Heikkilä. "Rethinking the Evaluation of Video Summaries." *CVPR*, 2019.
6. M. Gygli, H. Grabner, H. Riemenschneider, L. Van Gool. "Creating Summaries from User Videos." *ECCV*, 2014 (SumMe).
7. G. Farnebäck. "Two-Frame Motion Estimation Based on Polynomial Expansion." *SCIA*, 2003.
8. R. Zabih, J. Miller, K. Mai. "A Feature-Based Algorithm for Detecting and Classifying Scene Breaks." *ACM Multimedia*, 1995.
9. S. Dixon. "Onset Detection Revisited." *DAFx*, 2006 (Spectral Flux).
10. B. McFee et al. "librosa: Audio and Music Signal Analysis in Python." *SciPy*, 2015.
11. F. Pedregosa et al. "Scikit-learn: Machine Learning in Python." *JMLR* 12, 2011.
