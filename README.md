# duetq-lab

Phòng thí nghiệm exact quy mô nhỏ về **tối ưu chung codebook và assignment cho lượng tử hoá hậu huấn luyện (PTQ) ít bit**, dựa trên bài báo *DuetQ: Jointly Optimizing Codebooks and Assignments for Low-Bit Post-Training Quantization* (Zhexuan Gu, Zonglin Yang, Guan Wang, Yancheng Yuan; arXiv:2612.41241, nộp 24/12/2026, https://arxiv.org/abs/2612.41241). Lab chỉ đọc abstract nên **không tái lập thuật toán DuetQ gốc, reformulation tương đương của bài báo, chứng minh hội tụ R-linear, hay thực nghiệm LLM 1B–14B/diffusion transformer**; mô hình dưới đây do lab tự hình thức hoá quanh khẳng định trung tâm trong abstract (tách loss tái cấu trúc liên tục khỏi lượng tử hoá rời rạc, bài toán con lượng tử hoá có nghiệm exact cho cả affine quantizer lẫn codebook vô hướng phi đều), mọi số liệu là tính toán của lab (exact `Fraction` cho mô hình Hessian chéo, float có ghi rõ cho bảng Hessian tương quan, thư viện chuẩn Python thuần).

## Mô hình

- Một layer có trọng số vô hướng `w_i` (hữu tỉ exact) và proxy Hessian chéo `h_i > 0`. Codebook `k` mức `c_0..c_{k-1}` với assignment `a_i` tốn loss tái cấu trúc `Σ h_i (w_i − c_{a_i})²`.
- **Oracle exact**: DP phân hoạch liên tục trên trọng số đã sắp xếp (cụm tối ưu trong 1D luôn liên tục, kể cả có trọng số từng điểm), đối chiếu brute-force `k^n` assignment.
- **Luân phiên Lloyd** (assignment gần nhất, centroid có trọng số): mỗi nửa bước giải exact nên loss đơn điệu — nhưng vẫn kẹt cực tiểu địa phương. Biến thể cẩu thả: centroid không trọng số dưới Hessian lệch.
- **Affine quantizer** ép `c_j = a + s·j`: oracle liệt kê hợp thành yếu (mức được phép trống) + khớp `(a, s)` bình phương tối thiểu có trọng số exact từng phân hoạch. RTN là lưới min-max.
- **Proxy liên tục** tách tái cấu trúc khỏi codebook rời rạc bằng phạt `rho`: `Σ h_i (x_i − w_i)² + rho·Σ h_i (x_i − c_{a_i})²`, luân phiên exact từng khối.
- **Hessian tương quan** `H` đầy đủ ghép các toạ độ: assignment exact cho trước tâm là brute-force `k^n`, tâm exact cho trước assignment giải hệ tuyến tính `k×k`.

## Phát hiện chính (benchmark 10 bảng, ~59 giây)

- **Bước exact không cứu khỏi cực tiểu địa phương**: census `{0..3}^6`, k=2, khởi tạo min-max: Lloyd tối ưu 3.672/4.092 (89,74%), tỉ lệ loss/oracle trung bình 1,0589, tệ nhất 1,80. Multiset `{0..4}` cỡ 8, k=3, mọi khởi tạo từ giá trị phân biệt: 50,00% instance có >1 điểm cố định Lloyd phân biệt, 44,52% có khởi tạo dưới tối ưu, tệ nhất gấp 12 lần oracle. Ba instance n=14, k=4, mọi khởi tạo C(14,4)=1.001: 7–15 điểm cố định, basin toàn cục chỉ 16,18–38,06% khởi tạo, tệ nhất 2,50–4,05 lần oracle.
- **Centroid cẩu thả phá đơn điệu**: Hessian lệch `h ∈ {1,2,4,...,64}`, centroid trung bình thường: loss *tăng* giữa chừng ở 101/446 lần chạy (22,65%), kết quả cuối tệ hơn Lloyd bước exact ở 407/446 (91,26%), mức tăng đơn lẻ lớn nhất 159,554. Khởi tạo có mức chết (`[0,1,100]` trên 0..9, k=3) không bao giờ hồi sinh: loss 20 so oracle 9; khởi tạo trùng (`[0,0,9]`) cho 10,5.
- **Hessian lệch dời phân hoạch oracle tại ngưỡng exact**: trọng số {0,1,10,11}, k=2, `h=(r,r,1,1)`: phân hoạch lật tại đúng **r\*=359** (hai phân hoạch cùng tốn đúng 180), qua ngưỡng oracle dành trọn một mức cho trọng số nặng duy nhất 0 và gộp 1 với cặp nhẹ 10, 11; tại r=1024 codebook tối ưu không trọng số tốn 2,837 lần oracle có trọng số. Assignment từng toạ độ không chứa `h_i` — mọi ảnh hưởng Hessian đi qua centroid và phân hoạch.
- **Affine thua phi đều rõ, RTN thua nữa** (k=4, n=12): affine tối ưu/oracle trung bình 1,438 (uniform), 7,827 (bimodal), 2,263 (Laplace); RTN/oracle 2,399 / 23,200 / 4,037, tệ nhất 113,5 lần ở bimodal.
- **Một outlier: phi đều hấp thụ, affine bão hoà**: 9 trọng số đều 0..2 bước 1/4 cộng outlier M, k=4: từ M=4 oracle dành một mức riêng cho outlier, loss đứng yên 0,375 bất kể M; affine/oracle bão hoà đúng **10 lần** (M≥8), RTN/oracle bão hoà đúng **34 lần** (M≥16) — lưới đều không tệ thêm vô hạn mà kẹt ở hằng số do bulk bị dồn vào một mức.
- **Mỗi bit giảm lỗi ~4 lần, trừ khi hết giá trị phân biệt**: uniform 0..63 lỗi k=2/4/8/16 là 5456/1360/336/80 (giảm 4,01/4,05/4,20 lần mỗi bit); bimodal 4,05/4,20/5,00; đuôi nặng giảm 5,91 lần rồi về đúng 0 ở k=8 vì chỉ có 6 giá trị phân biệt.
- **Proxy liên tục đổi tốc độ, gần như không đổi basin**: assignment cố định, sai số tâm co đúng hệ số `rho/(1+rho)` mỗi vòng (kiểm exact) — phạt càng mạnh hội tụ càng *chậm*. Sau polish exact, đường proxy rơi vào basin khác Lloyd chỉ 0–2,13% lần chạy tuỳ rho, không nghiêng hẳn tốt/xấu; mục tiêu proxy đơn điệu theo cấu trúc nhưng loss lượng tử hoá thì không bảo đảm.
- **Hessian tương quan: bước exact không đồng nghĩa basin tốt hơn** (float, H = I + alpha·u·uᵀ, n=10, k=2, 30 instance mỗi alpha): alpha=0,9, loss/oracle trung bình của codebook chéo 1,037, luân phiên assignment-gần-nhất 1,079, luân phiên **exact cả hai khối 1,123** — assignment exact cho trước tâm nhảy tới cấu hình mà tâm exact kế tiếp kẹt tệ hơn; cả ba đều trên oracle brute-force.
- **Oracle ổn định gần như khắp nơi, thỉnh thoảng nhảy**: nhiễu một trọng số 0,01 (n=12, k=4, 200 lần): tâm dời tối đa trung bình 0,0053, nhưng tệ nhất 0,3783, 1/200 lần dời >0,1 — điểm lật phân hoạch là nơi codebook nhảy rời rạc.
- **Chi phí**: DP cần ~k·n²/2 đánh giá đoạn (n=1024, k=16: ~8,4 triệu) so brute-force `k^n` (log10 ≈ 1233) — nghiệm exact của bài toán con vô hướng là rẻ, cái đắt là Hessian tương quan phá tính liên tục của phân hoạch.

## Chạy

```bash
python3 -m unittest discover -s tests   # 22 test
python3 -m benchmarks.bench             # 10 bảng, ~59 giây
```

## Giới hạn

Chỉ đọc abstract arXiv:2612.41241; không tái lập reformulation/tốc độ R-linear/thực nghiệm gốc. Mô hình một layer, trọng số vô hướng, Hessian chéo trừ bảng 9; không có activation thật, không hiệu chuẩn, không ghép nhiều layer. Proxy `rho` là hình thức hoá của lab, không phải cơ chế DuetQ. Số liệu ngẫu nhiên dùng seed cố định ghi trong `benchmarks/bench.py`.

## English summary

Exact small-scale lab on jointly optimising scalar codebooks and assignments for low-bit PTQ, inspired by the DuetQ abstract (arXiv:2612.41241; abstract only, no reproduction of the original algorithm or experiments). A contiguous-segment DP gives the exact oracle for diagonal-Hessian reconstruction loss; Lloyd alternation with exact half-steps is monotone yet lands in local minima (global basin only 16–38% of data-point inits at n=14, k=4), an unweighted centroid under a skewed Hessian breaks monotonicity in 22.65% of runs, the oracle partition flips at an exact Hessian-ratio threshold r\*=359, optimal affine grids saturate at exactly 10x the nonuniform oracle under a single outlier (RTN 34x), the continuous-proxy penalty contracts centre error by exactly rho/(1+rho) per iteration while barely changing the basin, and under a correlated Hessian exact-block alternation can end in a worse basin than nearest-assignment alternation. Pure standard library, exact `Fraction` arithmetic except one labelled float table.
