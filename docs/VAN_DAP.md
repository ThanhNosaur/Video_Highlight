# Bộ câu hỏi ôn Vấn đáp – Đồ án CS232

> Mỗi câu có **câu trả lời ngắn (nói trong 30 giây)** và chỗ trong code để chỉ cho thầy xem.
> Ký hiệu: **[A]** = Thành viên A (Âm thanh & Đánh giá), **[B]** = Thành viên B (Video, Fusion & Demo), **[Chung]** = cả hai đều phải trả lời được.

---

## 1. Tổng quan đồ án [Chung]

**Q1. Đồ án giải quyết bài toán gì? Vì sao chọn bài toán này?**
Từ một video dài (trận bóng, livestream esports, video sự kiện), hệ thống tự động tạo một video ngắn chỉ gồm các khoảnh khắc gay cấn. Đây là bài toán *Video Summarization* (slide [14]). Bài toán có ích ngoài đời thực vì người xem không có thời gian xem cả trận 90 phút, còn người làm nội dung mất hàng giờ cắt highlight bằng tay. Đồ án dùng **cả 4 dạng kiến thức đã học**: âm thanh (sampling, STFT, Mel), ảnh (không gian màu HSV, histogram, biên Canny), video (frame sampling, shot boundary, keyframe) và nén/định dạng (H.264, AAC, FFmpeg).

**Q2. Tại sao gọi là "đa phương thức" (multimodal)?**
Vì hệ thống kết hợp hai nguồn thông tin độc lập là **âm thanh** và **hình ảnh**. Mỗi nguồn bắt được một loại tín hiệu gay cấn khác nhau: âm thanh bắt tiếng khán giả hò reo, bình luận viên hét to; hình ảnh bắt cầu thủ chạy nhanh, camera chuyển cảnh liên tục (replay). Khi kết hợp, tín hiệu nhiễu của nguồn này được nguồn kia bù lại (slide [12]: *Kết hợp đa phương thức*).

**Q3. Vẽ lại pipeline.**
Video → (FFmpeg) tách audio 16 kHz mono + lấy frame 2 fps 320 px → nhánh Âm thanh: RMS (dB), Spectral Flux, năng lượng 1.5–4 kHz → S_audio(t); nhánh Video: Optical Flow, HSV histogram diff, mật độ cắt cảnh → S_visual(t) → Fusion S(t) → chọn đoạn (đỉnh hoặc knapsack) → keyframe → FFmpeg cắt + fade + nối → highlight.mp4.
*(Code: [src/pipeline.py](../src/pipeline.py), hàm `analyze` và `select_highlights`.)*

**Q4. Chạy trên CPU có nhanh không? Tối ưu thế nào?**
Có. Với 1 tiến trình (OpenCV dùng 2 luồng), hệ thống chạy nhanh **19–35 lần thời gian thực**: video 10 phút mất khoảng 20–30 s. Toàn bộ
TVSum (210 phút) chạy 6 tiến trình song song mất 83 s. Ba kỹ thuật tối ưu chính:
1. Lấy mẫu **2 fps** thay vì 25–30 fps, nhờ vậy giảm số frame cần xử lý khoảng 15 lần.
2. Thu nhỏ frame về **320 px** chiều ngang, nên optical flow chạy nhanh hơn khoảng 20 lần so với 1080p.
3. Đọc frame và audio qua **pipe của FFmpeg**, không ghi file tạm. Kết quả phân tích được **cache** theo nội dung file, nên khi kéo thanh trượt trên giao diện thì không phải tính lại.

**Q5. Điểm mới so với bài lab trên lớp?**
(1) Hệ thống kết hợp 2 modality chứ không chỉ 1. (2) Có **mô hình AI học được** (Learned Fusion) huấn luyện từ nhãn của con người. (3) Được **đánh giá định lượng trên benchmark chuẩn TVSum** theo đúng giao thức của các bài báo. (4) Có ứng dụng web chạy được thật.

---

## 2. Nhánh Âm thanh [A]

**Q6. Tại sao resample về 16 kHz mono?**
Theo định lý lấy mẫu Nyquist, tần số lấy mẫu 16 kHz biểu diễn được các thành phần tần số tới **8 kHz**. Dải này đã bao trùm giọng nói, tiếng hò reo (năng lượng chính ở 1.5–4 kHz), tiếng còi và tiếng vỗ tay. So với 44.1 kHz stereo, dữ liệu giảm khoảng **5.5 lần**: 44.1/16 ≈ 2.76, nhân thêm 2 vì bỏ một kênh. Đây chính là kỹ thuật *Downsampling* trong slide [7]. Bỏ stereo vì việc phân tích không cần thông tin vị trí âm thanh. 16 kHz cũng là chuẩn của nhận dạng giọng nói (slide [8], pipeline Speech Recognition).

**Q7. RMS là gì? Tại sao đổi sang dB?**
RMS = √(mean(x²)) trong một khung 64 ms, đo **biên độ hiệu dụng**, tức độ to của âm thanh (slide [6], *Amplitude*). Đổi sang dB bằng công thức 20·log10(RMS) vì tai người cảm nhận độ to theo **thang logarit**: âm lượng tăng gấp đôi chỉ tương ứng +6 dB.
*(Code: `frame_features` và `analyze_audio` trong [src/audio_analyzer.py](../src/audio_analyzer.py).)*

**Q8. STFT là gì? Tham số dùng?**
STFT (Short-Time Fourier Transform) cắt tín hiệu thành các khung ngắn, nhân với cửa sổ Hann rồi lấy FFT từng khung. Kết quả là **spectrogram**: cường độ của từng tần số theo thời gian (slide [8]). Tham số: n_fft = 1024 mẫu (64 ms), hop = 256 mẫu (16 ms). Độ phân giải tần số = 16000/1024 ≈ **15.6 Hz/bin**.

**Q9. Spectral Flux là gì, tại sao phản ánh "gay cấn"?**
Spectral Flux là tổng các phần **tăng** năng lượng giữa 2 khung liên tiếp trên log-Mel-spectrogram: flux(t) = mean_f max(0, S(f,t) − S(f,t−1)). Giá trị flux cao nghĩa là âm thanh **thay đổi đột ngột**, ví dụ khán giả bùng nổ, tiếng còi, tiếng sút bóng hoặc tiếng nổ chiêu trong game. Đây cũng là cách thư viện librosa phát hiện *onset*.

**Q10. Mel-spectrogram khác spectrogram thường ở đâu?**
Mel-spectrogram có trục tần số được chuyển sang **thang Mel**, mô phỏng cách tai người cảm nhận cao độ: phân giải mịn ở tần số thấp, thô dần ở tần số cao. Công thức: mel = 2595·log10(1 + f/700). Hệ thống dùng 64 dải Mel (slide [8]).

**Q11. Vì sao dùng dải 1.5–4 kHz?**
Tiếng đám đông hò reo, tiếng huýt sáo, còi trọng tài và tiếng hét của bình luận viên tập trung năng lượng ở dải này, còn tiếng ồn nền sân vận động và tiếng trống nằm ở tần số thấp hơn. Hệ thống nhân tỷ lệ năng lượng dải này với độ to, vì lúc im lặng tỷ lệ này có thể cao do nhiễu dù không có gì xảy ra.

**Q12. "Loud contrast" (độ vọt âm lượng) là gì?**
Loud contrast = âm lượng dB − **median trượt 60 giây**. Trận đấu lúc nào cũng có tiếng bình luận nền, nên khoảnh khắc đáng chú ý là lúc âm thanh **to hơn hẳn so với xung quanh**, không phải lúc to tuyệt đối. Đặc trưng này giúp hệ thống không bị lừa khi cả hiệp 2 được thu âm to hơn hiệp 1.

**Q13. Chuẩn hóa robust là gì, sao không dùng min-max?**
Chuẩn hóa robust cắt dữ liệu ở **phân vị 2% và 98%** rồi mới đưa về [0, 1]. Nếu dùng min-max, chỉ một tiếng nổ micro hay một tiếng "bụp" đã làm giá trị max rất lớn và ép toàn bộ phần còn lại về gần 0.

**Q14. Nếu video không có tiếng thì sao?**
`load_audio` trả về mảng rỗng và `has_audio` = False. Khi đó hàm fusion tự động chỉ dùng S_visual, và giao diện hiển thị cảnh báo.

---

## 3. Nhánh Video [B]

**Q15. Frame sampling 2 fps có làm mất highlight không?**
Không. Một pha bóng hay một pha giao tranh kéo dài vài giây, nên lấy 1 frame mỗi 0.5 s là đủ để thấy chuyển động. Đây là *Uniform Sampling* (slide [13]). Đánh đổi: các chuyển cảnh kiểu dissolve rất nhanh có thể bị bỏ sót.

**Q16. Tại sao dùng không gian màu HSV thay vì RGB để so sánh frame?**
HSV tách **màu sắc (H, S)** khỏi **độ sáng (V)**. Hệ thống chỉ dùng histogram 2 chiều H×S (16×16 bin) và bỏ kênh V, nên khi đèn flash, mây che nắng hay camera tự chỉnh phơi sáng thì histogram ít thay đổi. Nhờ vậy giảm báo nhầm chuyển cảnh, đúng với thách thức *"cảnh có ánh sáng biến đổi mạnh dễ bị nhầm thành shot khác"* nêu trong slide [13].

**Q17. Khoảng cách Bhattacharyya là gì?**
Khoảng cách Bhattacharyya đo độ khác nhau giữa 2 phân bố xác suất (2 histogram đã chuẩn hóa), có giá trị từ 0 (giống hệt) tới 1 (không chồng lấp). Khi khoảng cách vượt **0.45** và là **cực đại cục bộ** thì hệ thống coi đó là một *hard cut*.
*(Code: `hsv_histogram` và `detect_cuts` trong [src/video_analyzer.py](../src/video_analyzer.py).)*

**Q18. Edge Change Ratio (ECR) là gì?**
Hệ thống dò biên Canny trên 2 frame và đếm tỷ lệ **biên mới xuất hiện** cùng tỷ lệ **biên biến mất** (sau khi giãn biên 2 px để chịu được chuyển động nhỏ). ECR = giá trị lớn hơn trong 2 tỷ lệ này. ECR cao nghĩa là cấu trúc ảnh thay đổi hoàn toàn, tức có chuyển cảnh (slide [13]). Trong hệ thống, ECR được dùng làm đặc trưng cho mô hình AI.

**Q19. Optical Flow Farneback hoạt động thế nào?**
Thuật toán xấp xỉ vùng lân cận của mỗi pixel bằng một **đa thức bậc 2**, rồi ước lượng độ dịch chuyển (dx, dy) sao cho 2 đa thức của 2 frame khớp nhau. Thuật toán chạy trên **kim tự tháp ảnh** (3 tầng) để bắt được cả chuyển động lớn. Kết quả là một vector chuyển động cho **mọi pixel** (dense flow). Độ lớn trung bình của các vector chính là mức độ chuyển động.

**Q20. Tách chuyển động camera khỏi chuyển động vật thể bằng cách nào?**
Khi camera lia, gần như mọi pixel dịch chuyển cùng hướng, nên **vector median** của toàn bộ flow chính là chuyển động camera. Lấy flow trừ đi median thì phần còn lại là chuyển động của vật thể (cầu thủ chạy, nhân vật di chuyển). Hai đặc trưng này được tách riêng vì camera lia theo bóng không có nghĩa là có pha gay cấn.

**Q21. Tại chỗ cắt cảnh, optical flow có đúng không?**
Không đúng, vì 2 frame có nội dung khác nhau nên flow cho ra giá trị vô nghĩa và rất lớn. Vì vậy tại các bước bị đánh dấu là cut, hệ thống **nội suy** giá trị chuyển động từ 2 bước lân cận.

**Q22. "Shot density" (mật độ chuyển cảnh) để làm gì?**
Shot density là số lần cắt cảnh trong cửa sổ ±3 s. Sau bàn thắng, đạo diễn truyền hình liên tục cắt sang cầu thủ ăn mừng, khán giả, HLV và replay nhiều góc, nên mật độ cắt cảnh tăng vọt. Đây là "dấu hiệu biên tập" rất mạnh của highlight.

**Q23. Keyframe được chọn thế nào?**
Hệ thống dùng phương pháp **Middle frame** (slide [13]): lấy frame ở giữa mỗi đoạn highlight bằng `ffmpeg -ss t -frames:v 1`. Keyframe được dùng làm ảnh thumbnail trên giao diện.

---

## 4. Fusion & chọn đoạn [B]

**Q24. Công thức hợp nhất?**
S(t) = G_σ * (w_a·S_audio(t) + w_v·S_visual(t)), với w_a + w_v = 1. Đây là **late fusion**: mỗi modality cho ra điểm riêng rồi mới cộng có trọng số. Sau đó làm mượt Gaussian với σ = 1.5 s để bỏ dao động lặt vặt, rồi chuẩn hóa về [0, 1].

**Q25. Late fusion khác Early fusion?**
- **Late fusion** cộng **điểm số** của từng modality. Cách này đơn giản, giải thích được, và chọn trọng số bằng tay (preset).
- **Early (feature-level) fusion** nối **đặc trưng** của 2 modality thành một vector rồi cho mô hình học. Đây chính là Learned Fusion của nhóm: mô hình tự học được tương tác giữa các đặc trưng, ví dụ "to + nhiều chuyển động mới là highlight".

**Q26. Chọn đoạn theo đỉnh hoạt động thế nào?**
`scipy.signal.find_peaks` tìm các đỉnh của S(t), mỗi đỉnh cách nhau ít nhất `min_peak_distance` giây. Hệ thống xếp các đỉnh từ cao xuống thấp, mỗi đỉnh mở rộng thành đoạn [t − pre_pad, t + post_pad], các đoạn chồng nhau được gộp lại, và quá trình dừng khi tổng thời lượng đạt mục tiêu. Với bóng đá, pre_pad = 8 s vì cần thấy pha dàn xếp **trước** bàn thắng, đỉnh âm thanh chỉ đến khi bóng đã vào lưới.

**Q27. Knapsack (bài toán cái túi) dùng ở đâu, tại sao?**
Đây là **giao thức chuẩn của benchmark TVSum/SumMe**: chia video thành các shot, mỗi shot có "giá trị" = tổng điểm và "trọng lượng" = độ dài. Hệ thống chọn tập shot có tổng giá trị lớn nhất mà tổng độ dài ≤ 15% video, giải bằng **quy hoạch động** với độ phức tạp O(số shot × dung lượng).
*(Code: `knapsack_select` trong [src/fusion_cutter.py](../src/fusion_cutter.py).)*

**Q28. Cắt video bằng FFmpeg thế nào để chính xác & khớp tiếng?**
Đặt `-ss` trước `-i` để **seek nhanh** tới gần vị trí cần cắt, rồi **encode lại** bằng H.264 (CRF 23) và AAC 128 kbps, nhờ vậy cắt chính xác tới từng frame. Nếu dùng `-c copy` thì chỉ cắt được ở keyframe (I-frame), sẽ lệch tới vài giây. Mỗi đoạn có fade in/out 0.4 s cho cả hình (`fade`) lẫn tiếng (`afade`). Cuối cùng nối các đoạn bằng *concat demuxer* `-c copy`, không encode lần 2 vì các đoạn đã cùng thông số.

**Q29. CRF là gì? Liên quan nén thế nào?**
CRF (Constant Rate Factor) là chế độ nén **chất lượng không đổi** của x264: thang 0 (lossless) tới 51 (tệ nhất). Giá trị 23 là mặc định, cân bằng giữa chất lượng và dung lượng. H.264 là nén **mất dữ liệu** (lossy), khai thác dư thừa không gian (giống JPEG) và dư thừa thời gian (I/P/B-frame, bù chuyển động). AAC cũng là nén lossy dựa trên mô hình tâm lý âm học (slide [7]).

---

## 5. Mô hình AI & Đánh giá [A]

**Q30. TVSum là gì?**
TVSum (Song et al., CVPR 2015) gồm **50 video YouTube thuộc 10 thể loại** (thay lốp xe, diễu hành, flash mob, dog show, parkour…). Mỗi video có **20 người** chấm độ quan trọng từ 1 đến 5 cho từng đoạn 2 giây. Đây là dataset chuẩn được nêu trong slide [14] (cùng với SumMe).

**Q31. F-score được tính thế nào?**
1. Tóm tắt của máy = các shot được knapsack chọn với ngân sách 15%.
2. Tóm tắt của mỗi người = knapsack 15% trên điểm của người đó, dùng cùng tập shot.
3. Precision = phần trùng / độ dài tóm tắt của máy; Recall = phần trùng / độ dài tóm tắt của người; F1 = 2PR/(P+R).
4. Lấy **trung bình trên 20 người** (theo giao thức của Zhang et al., 2016).

**Q32. Sao còn dùng Kendall τ / Spearman ρ?**
Otani et al. (CVPR 2019) chỉ ra rằng F-score kiểu knapsack **ít nhạy**: ngay cả điểm ngẫu nhiên cũng đạt F1 khá cao, vì knapsack ưu tiên chọn các shot ngắn. Kendall τ và Spearman ρ đo **độ tương quan thứ hạng** giữa điểm dự đoán và điểm của con người, phản ánh trực tiếp chất lượng của hàm chấm điểm. Hệ số τ nằm trong khoảng −1 đến 1; điểm ngẫu nhiên cho τ ≈ 0.

**Q33. "Human upper bound" là gì?**
Lấy từng người trong 20 người, coi người đó như một "mô hình" rồi so với 19 người còn lại. Con số này cho biết **mức đồng thuận giữa người với người**, tức giới hạn trên thực tế mà một mô hình có thể đạt.

**Q34. Learned Fusion huấn luyện thế nào? Có bị overfit/"học tủ" không?**
Đầu vào là 9 đặc trưng (4 âm thanh, 5 hình ảnh) cộng thêm các phiên bản làm mượt ở 2 thang thời gian (2 s và 8 s), tổng cộng 27 chiều mỗi bước 0.5 s. Nhãn là **thứ hạng (percentile)** của điểm trung bình 20 người trong từng video. Hai mô hình được dùng là **Ridge Regression** và **HistGradientBoosting**. Đánh giá bằng **5-fold cross-validation theo video**: mỗi fold có 1 video của mỗi thể loại, và **video dùng để test không bao giờ xuất hiện trong tập train**, nên không có chuyện học tủ. Trọng số w_a của late fusion cũng được chọn trên 4 fold train rồi đánh giá trên fold còn lại. Toàn bộ quy trình được **lặp lại với 20 cách chia fold** và báo cáo trung bình ± độ lệch chuẩn, vì với 50 video một lần chia có thể may hoặc rủi. Điểm cần nói thật: siêu tham số của GBM được chọn bằng CV trên chính TVSum nên điểm của GBM có thể hơi lạc quan.

**Q35. Vì sao không dùng deep learning (CNN/Transformer)?**
(1) TVSum chỉ có 50 video, quá ít để huấn luyện mạng sâu từ đầu. (2) Đồ án yêu cầu chạy CPU nhanh trên laptop. (3) Đặc trưng thủ công **giải thích được**: hệ số Ridge cho biết đặc trưng nào quan trọng. Hướng mở rộng là thay đặc trưng thủ công bằng embedding pretrained (CLIP cho ảnh, PANNs/YAMNet cho âm thanh), chi tiết trong báo cáo, mục *Hướng phát triển*.

**Q36. Precision/Recall/IoU cho video tự gán nhãn?**
Đổi các khoảng [start, end] thành mask nhị phân theo bước 0.1 s rồi tính: Precision = |dự đoán ∩ nhãn| / |dự đoán|, Recall = |dự đoán ∩ nhãn| / |nhãn|, IoU = |giao| / |hợp|. Compression ratio = độ dài video gốc / độ dài highlight.

---

## 6. Câu hỏi "bẫy" thường gặp [Chung]

**Q37. Hạn chế lớn nhất của hệ thống?**
- Âm thanh to **không phải lúc nào cũng là highlight**: quảng cáo, nhạc nền hay MC nói to đều có thể gây báo nhầm.
- Hệ thống không hiểu **ngữ nghĩa**: không biết đâu là bàn thắng, đâu là pha bỏ lỡ. Muốn vậy cần nhận dạng hành động hoặc đọc bảng tỷ số bằng OCR (slide [14], *Video Text Spotting*).
- Trên TVSum, nhiều video là cảnh hướng dẫn (thay lốp xe, làm sandwich) có nhạc nền đều đều, nên âm thanh gần như vô dụng. Đây là lý do cần fusion.

**Q38. Nếu thầy đưa 1 video bất kỳ, demo được không?**
Được. Trên giao diện, chọn "Tải lên", chọn preset rồi bấm "Phân tích". Một video 10 phút mất khoảng 20–30 giây xử lý. Sau đó có thể kéo thanh trượt để xem kết quả thay đổi tức thì, nhờ đặc trưng đã được cache.

**Q39. Mỗi thành viên làm phần nào?**
- A: `audio_analyzer.py`, `evaluate.py`, `learned_fusion.py`, `scripts/run_benchmark.py`, chương Âm thanh và Đánh giá trong báo cáo.
- B: `video_analyzer.py`, `fusion_cutter.py`, `pipeline.py`, `app.py`, chương Video, Fusion và Demo.

**Q40a. Kết quả chính trên TVSum là gì? Có tốt không? [A]**
Heuristic hình ảnh đạt **Kendall τ = 0.090**; Learned GBM (âm thanh + hình) đạt **τ = 0.087 ± 0.006, Spearman
ρ = 0.116 ± 0.008** (± là độ lệch chuẩn giữa 20 lần chia fold). So sánh:
- con người với nhau đạt τ = 0.177, nên hệ thống đạt khoảng một nửa mức này;
- ngẫu nhiên đạt τ ≈ 0 (p < 10⁻⁶);
- theo Otani et al. (2019), các mô hình deep learning dppLSTM và DR-DSN chỉ đạt τ = 0.042 và 0.020 (đo theo frame,
  không hoàn toàn cùng điều kiện).

Như vậy, với đặc trưng thủ công chạy trên CPU, kết quả của nhóm là hợp lý.

**Q40b. Mô hình học máy có tốt hơn heuristic không? Âm thanh có thật sự giúp ích không?**
- **Học máy chưa tốt hơn heuristic.** GBM âm thanh + hình (τ = 0.087) tương đương Video-only heuristic (0.090; p = 1.00),
  còn F1 thấp hơn (18.7% so với 21.0%). Riêng chuyển động vật thể đã đạt τ = 0.101. Lý do chính là chỉ có 50 video huấn
  luyện.
- **Âm thanh giúp GBM nhưng không giúp Ridge.** GBM tăng τ từ 0.073 lên 0.087 (+19%, p = 0.028, 19/20 lần chia); Ridge
  giảm từ 0.090 xuống 0.082 (p = 0.042). Giải thích hợp lý nhất là GBM học được tương tác phi tuyến giữa âm thanh và
  hình, còn mô hình tuyến tính thì không; nhóm chưa kiểm chứng riêng điều này.
- Dùng Kendall τ làm chỉ số chính vì F1 knapsack ít phân biệt: ngẫu nhiên đã đạt 15.3%, và knapsack ưu tiên các shot
  ngắn (Otani 2019).

**Q40b′. Vì sao phải lặp lại cross-validation 20 lần?**
Vì τ của GBM dao động từ 0.074 đến 0.098 chỉ do đổi cách chia fold. Nếu chỉ báo cáo một lần chia, con số có thể cao do
may mắn. Trung bình 20 lần kèm độ lệch chuẩn phản ánh đúng hơn chất lượng thật.

**Q40c. Vì sao âm thanh yếu trên TVSum mà nhóm vẫn đặt w_a = 0.65 cho bóng đá?**
TVSum là video người dùng tự quay, có nhạc nền hoặc lời thuyết minh, và không có khán giả. Phân tích theo thể loại
cho thấy âm thanh **có ích** ở flash mob, diễu hành, parkour (có đám đông), nhưng **có hại** ở video hướng dẫn
(sandwich, thay lốp). Truyền hình bóng đá có tiếng khán giả bùng nổ đúng lúc bàn thắng, giống nhóm "có ích". Vì vậy
trọng số phải đi theo thể loại, và đó là lý do hệ thống có preset. Đây cũng là hạn chế nhóm đã ghi rõ: chưa có
benchmark thể thao có nhãn.

**Q40d. Kiểm định Wilcoxon là gì?**
Wilcoxon signed-rank là kiểm định phi tham số cho dữ liệu **theo cặp**: cùng 50 video, so điểm của 2 phương pháp
trên từng video. Kiểm định này không giả định phân phối chuẩn. p < 0.05 nghĩa là khác biệt khó xảy ra do ngẫu nhiên.

**Q40. Thay đổi σ làm mượt ảnh hưởng gì?**
σ nhỏ thì S(t) "giật", có nhiều đỉnh nhỏ, nên highlight bị vụn thành nhiều đoạn ngắn. σ lớn thì các đỉnh gần nhau bị gộp, nên có thể mất một pha ngắn nằm giữa 2 pha dài. Mặc định σ = 1.5 s, tương ứng 3 bước.
