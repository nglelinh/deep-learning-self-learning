---
layout: post
title: "26-11 CS336 (3/5): Mở rộng và đánh giá — Scaling Laws, Inference & Evaluation"
chapter: '26'
order: 12
owner: Deep Learning Course
lang: vi
categories:
- chapter26
---

# Stanford CS336 (3/5): Mở rộng quy mô, Suy luận và Đánh giá LLM

Khi chi phí một lần huấn luyện mô hình biên lên tới hàng chục triệu USD, bạn không thể đoán mò kích thước mô hình hay số lượng token bằng cách thử trực tiếp ở quy mô lớn. Nhóm kiến thức thứ ba của **[Stanford CS336 (Spring 2026)](https://cs336.stanford.edu/)** (Bài giảng 9–12 & Assignment 3: Scaling) giải quyết ba bài toán định lượng then chốt: **dự đoán hiệu năng trước khi huấn luyện (Scaling Laws)**, **tối ưu chi phí sinh câu trả lời (Inference)** và **đo lường trung thực năng lực mô hình (Evaluation)**.

<div class="textbook-objectives" markdown="1">
**Mục tiêu học tập (Bài giảng 9–12 & Assignment 3: Scaling):**
- Nắm vững **Định luật mở rộng (Scaling Laws)** theo hàm lũy thừa (Kaplan vs. Chinchilla), phương pháp đường đồng mức **IsoFLOP** và chiến lược huấn luyện vượt ngưỡng Chinchilla (*over-training*) cho chi phí suy luận.
- Phân tích hai pha của quá trình **Inference** (**Prefill** *compute-bound* vs. **Decode** *memory-bandwidth-bound*), tính kích thước **KV-Cache**, hiểu **Continuous Batching**, **PagedAttention**, **Speculative Decoding** và lượng tử hóa (`FP8`/`INT4`).
- Thiết kế quy trình **Đánh giá mô hình** chuẩn mực: phân biệt perplexity với chuẩn hạ nguồn (**HELM**, **MMLU**, **GSM8K/MATH**, **HumanEval**), kiểm soát thiên lệch của **LLM-as-a-Judge** và phát hiện ô nhiễm dữ liệu (*data contamination*).
</div>

## 1. Bài toán mở đầu

Giả sử nhóm bạn được cấp ngân sách tính toán cố định $$C = 10^{23}\text{ FLOPs}$$. Bạn có thể huấn luyện một mô hình lớn $$100\text{B}$$ tham số trên ít dữ liệu ($$167\text{B}$$ token), hoặc một mô hình $$10\text{B}$$ tham số trên rất nhiều dữ liệu ($$1.67\text{T}$$ token), hoặc một điểm cân bằng ở giữa. Sau khi huấn luyện xong, mô hình lại phải phục vụ hàng triệu lượt hỏi đáp mỗi ngày với độ trễ đầu ra thấp và được đánh giá khách quan so với các mô hình khác.

**Câu hỏi:** Ta phải phân bổ ngân sách $$C$$ giữa $$N$$ và $$D$$ theo quy luật nào, tối ưu hệ thống sinh token ở pha suy luận ra sao, và đánh giá thế nào để điểm benchmark phản ánh đúng năng lực thực?

## 2. Trực giác và Khám phá

<img src="{{ site.baseurl }}/img/chapter_img/chapter26/cs336_03_scaling_inference_vi.svg" alt="Đường cong IsoFLOP và đường biên tối ưu Chinchilla cùng giải phẫu hai pha suy luận LLM Prefill (TTFT) và Decode (TPOT)" style="max-width: 100%; height: auto;" />

*Hình: Đường cong IsoFLOP xác định đường biên tối ưu Chinchilla (trái) và giải phẫu hai pha suy luận Prefill (Compute-Bound) so với Decode (Memory-Bandwidth-Bound) (phải).*

- **Scaling Laws biến huấn luyện LLM từ nghệ thuật thành khoa học dự đoán:** Bằng cách chạy một loạt thí nghiệm nhỏ có kiểm soát ở nhiều mức ngân sách $$C_1 < C_2 < \dots < C_k$$ (vẽ các đường cong **IsoFLOP** theo $$N$$ với từng mức $$C$$ cố định), ta ngoại suy được kích thước mô hình tối ưu $$N^*(C)$$, lượng dữ liệu tối ưu $$D^*(C)$$ và giá trị hàm mất mát dự kiến trước khi bấm nút chạy lớn.
- **Tối ưu huấn luyện khác tối ưu suy luận:** Định luật Chinchilla khuyên $$D^* \approx 20 N$$ để tối thiểu hóa mất mát cho một ngân sách *huấn luyện* cố định. Tuy nhiên, nếu mô hình được gọi hàng tỷ lần sau khi triển khai (như Llama 3 8B huấn luyện trên 15 nghìn tỷ token, tức $$D / N \approx 1875$$), việc **huấn luyện vượt ngưỡng** (*inference-optimal over-training*) giúp có một mô hình nhỏ hơn nhưng thông minh hơn và rẻ hơn nhiều khi phục vụ.
- **Inference bị chi phối bởi hai pha hoàn toàn trái ngược:**
  - **Prefill (xử lý prompt):** Toàn bộ $$S_{\text{in}}$$ token đầu vào chạy song song qua các phép nhân ma trận lớn — tương tự lượt xuôi khi huấn luyện, tức **compute-bound** (quyết định *Time-to-First-Token* — TTFT).
  - **Decode (sinh từng token mới):** Mỗi bước chỉ tạo $$1$$ token/yêu cầu, phải đọc toàn bộ trọng số mô hình và **KV-Cache** từ HBM — tức **memory-bandwidth-bound** (quyết định *Time-Per-Output-Token* — TPOT).
- **Đánh giá (Evaluation) khó không kém huấn luyện:** Perplexity đo độ khớp xác suất trên tập kiểm tra, nhưng không đảm bảo khả năng suy luận hay tuân lệnh. Trong khi đó, các bộ benchmark tĩnh dễ bị **rò rỉ dữ liệu kiểm tra** vào tập tiền huấn luyện (*data contamination*) và chịu tác động của **Định luật Goodhart** (*khi một thước đo trở thành mục tiêu tối ưu, nó không còn là thước đo tốt*).

## 3. Định nghĩa và Kết quả chính

<div class="textbook-theorem" markdown="1">
**Kết quả 1 (Định luật mở rộng Chinchilla — Hoffmann et al., 2022).**
Hàm mất mát cross-entropy dự kiến của mô hình $$N$$ tham số huấn luyện trên $$D$$ token tuân theo dạng tham số:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}},
$$

với $$E$$ là entropy nội tại không thể giảm thêm của ngôn ngữ tự nhiên, còn $$\alpha \approx 0.34$$, $$\beta \approx 0.28$$. Dưới ràng buộc ngân sách tính toán $$C \approx 6ND$$, bài toán tối ưu $$\min_{N, D} L(N, D)$$ cho nghiệm tỷ lệ cân bằng:

$$
N^*(C) \propto C^{a}, \qquad D^*(C) \propto C^{b}, \qquad a = \frac{\beta}{\alpha + \beta} \approx 0.45\text{–}0.50, \qquad b = \frac{\alpha}{\alpha + \beta} \approx 0.50\text{–}0.55.
$$

Trên thực tế (xấp xỉ $$a \approx b \approx 0.5$$), quy tắc ngón tay cái **Chinchilla compute-optimal** là:

$$
D^* \approx 20 N, \qquad N^* \approx \sqrt{\frac{C}{120}}, \qquad D^* \approx \sqrt{\frac{10 C}{3}}.
$$
</div>

<div class="textbook-definition" markdown="1">
**Định nghĩa 1 (Dung lượng KV-Cache và Giới hạn thông lượng Decode).**
Xét một mô hình decoder có $$L$$ tầng, $$n_{\text{kv}}$$ đầu KV, kích thước mỗi đầu $$d_h$$, độ dài chuỗi $$S$$, kích thước batch $$B$$ và độ chính xác $$b$$ byte/giá trị (ví dụ $$b = 2$$ cho `BF16`, $$b = 1$$ cho `FP8`). Tổng dung lượng **KV-Cache** (hệ số $$2$$ cho cả $$K$$ và $$V$$) là:

$$
M_{\text{KV}} = 2 \cdot L \cdot n_{\text{kv}} \cdot d_h \cdot S \cdot B \cdot b \quad (\text{byte}).
$$

Trong pha decode ở batch $$B = 1$$, để sinh $$1$$ token, GPU phải đọc tối thiểu toàn bộ trọng số ($$b N$$ byte) cùng KV-Cache từ HBM có băng thông $$\beta_{\text{mem}}$$. Do đó, tốc độ sinh tối đa bị chặn trên bởi:

$$
\text{tokens/s}_{\max} \le \frac{\beta_{\text{mem}}}{b N + M_{\text{KV}}}.
$$
</div>

<div class="textbook-definition" markdown="1">
**Định nghĩa 2 (Các kỹ thuật tăng tốc Inference trọng tâm).**
- **Continuous (Iteration-level) Batching:** Lập lịch lại batch ở từng bước sinh token thay vì chờ câu dài nhất trong batch kết thúc.
- **PagedAttention (vLLM):** Quản lý KV-Cache theo các trang bộ nhớ không liền kề (*virtual memory paging*), loại bỏ phân mảnh bộ nhớ và cho phép chia sẻ tiền tố (*prefix caching*).
- **Speculative Decoding:** Dùng một mô hình nháp nhỏ (*draft model*) sinh nhanh $$\gamma$$ token liên tiếp, sau đó cho mô hình đích lớn (*target model*) kiểm tra song song cả $$\gamma$$ token trong một lượt xuôi duy nhất (biến pha decode thành tính toán dạng prefill) và dùng bước chấp nhận–từ chối (*rejection sampling*) bảo toàn **chính xác 100% phân bố xác suất** của mô hình đích.
</div>

## 4. Ví dụ minh họa và Tính toán

<div class="textbook-example" markdown="1">
**Ví dụ 1 (Phân bổ $$N^*$$ và $$D^*$$ theo Chinchilla cho $$C = 10^{23}\text{ FLOPs}$$).**
Áp dụng quy tắc $$C \approx 6ND$$ và $$D^* \approx 20 N$$:

$$
6 N^* (20 N^*) = 120 (N^*)^2 = 10^{23} \implies N^* = \sqrt{\frac{10^{23}}{120}} \approx 2.89 \times 10^{10} \approx 28.9\text{B tham số}.
$$

Lượng token huấn luyện tối ưu tương ứng:

$$
D^* \approx 20 N^* \approx 5.77 \times 10^{11} \approx 577\text{B token}.
$$

Nếu thay vào đó bạn muốn phục vụ mô hình rẻ hơn $$4\times$$ ở pha suy luận, bạn có thể chọn mô hình $$N = 8\text{B}$$ và huấn luyện vượt ngưỡng trên $$D = \frac{10^{23}}{6 \times 8 \times 10^9} \approx 2.08\text{T}$$ token ($$D/N \approx 260$$).
</div>

<div class="textbook-example" markdown="1">
**Ví dụ 2 (Tính KV-Cache và trần tốc độ decode cho Llama-3 8B).**
Xét cấu hình kiểu Llama-3 8B ở `BF16` ($$b = 2$$ byte): $$N = 8\text{B}$$, $$L = 32$$ tầng, GQA với $$n_{\text{kv}} = 8$$, $$d_h = 128$$, ngữ cảnh $$S = 8192$$, batch $$B = 1$$:

1. **KV-Cache cho 1 yêu cầu:**

$$
M_{\text{KV}} = 2 \times 32 \times 8 \times 128 \times 8192 \times 1 \times 2 \approx 1.074 \times 10^9 \text{ byte} \approx 1.0 \text{ GiB}.
$$

(Nếu dùng MHA chuẩn với $$n_{\text{kv}} = 32$$, KV-Cache sẽ phình lên tới $$4.0\text{ GiB}$$/yêu cầu — gấp $$4\times$$!)

2. **Trần tốc độ decode trên H100 ($$\beta_{\text{mem}} = 3.35\text{ TB/s}$$):** Trọng số `BF16` chiếm $$2 \times 8\text{ GB} = 16\text{ GB}$$, cộng KV-Cache $$1.07\text{ GB}$$ là $$17.07\text{ GB}$$/token:

$$
\text{tokens/s}_{\max} \le \frac{3350\text{ GB/s}}{17.07\text{ GB}} \approx 196 \text{ token/giây}.
$$
</div>

## 5. Ứng dụng

- **CS336 Assignment 3 (Scaling):** Sinh viên truy vấn một API huấn luyện có giới hạn ngân sách FLOPs, thiết kế thí nghiệm IsoFLOP và khớp đường cong Scaling Law để dự đoán chính xác siêu tham số tối ưu cho quy mô lớn hơn nhiều lần.
- **Đánh giá toàn diện (HELM — Stanford CRFM):** Thay vì nhìn một con số duy nhất, khung đánh giá hiện đại đo đa chiều: độ chính xác (*MMLU*, *MATH*, *SWE-bench*), độ hiệu chỉnh (*calibration*), tính bền vững (*robustness*), công bằng, độc hại và hiệu suất suy luận; kết hợp kiểm tra rò rỉ n-gram / perplexity trên dữ liệu mới phát hành (*live benchmarks*).
- **Liên kết trong khóa học:** Xem thêm chi tiết kỹ thuật phục vụ tại [26-04 Phục vụ và hiệu năng]({{ site.baseurl }}/contents/vi/chapter26/26_04_Serving_and_Efficiency/).

## 6. Bài tập và mở rộng

### Bậc 1: Tính toán cơ bản
1. Một mô hình $$N = 70\text{B}$$ được lượng tử hóa sang `INT4` ($$b = 0.5$$ byte/tham số). Bỏ qua KV-Cache, tính tốc độ sinh token tối đa (batch $$B = 1$$) trên một GPU có băng thông HBM $$\beta_{\text{mem}} = 3.35\text{ TB/s}$$.

<details markdown="1">
<summary>Đáp án</summary>
Dung lượng trọng số ở `INT4` là $$0.5 \times 70 = 35\text{ GB}$$. Tốc độ sinh tối đa: $$\frac{3350}{35} \approx 95.7\text{ token/giây}$$ (cao gấp $$4\times$$ so với `BF16` vốn cần $$140\text{ GB}$$ và không vừa trên một GPU $$80\text{ GB}$$).
</details>

### Bậc 2: Hiểu khái niệm
2. Vì sao tăng kích thước batch $$B$$ khi phục vụ suy luận giúp tăng mạnh tổng thông lượng (token/giây toàn hệ thống) nhưng lại làm tăng độ trễ từng người dùng?

<details markdown="1">
<summary>Đáp án</summary>
Ở pha decode, GPU phải đọc toàn bộ trọng số $$bN$$ từ HBM cho mỗi bước sinh bất kể $$B = 1$$ hay $$B = 32$$. Khi tăng $$B$$, cùng một lần đọc trọng số phục vụ đồng thời $$B$$ chuỗi nên cường độ số học tăng lên gần tỷ lệ thuận với $$B$$, đẩy tổng thông lượng lên mạnh. Tuy nhiên, mỗi bước phải đọc thêm $$B$$ bản KV-Cache và tính nhiều hơn nên thời gian mỗi bước (TPOT) tăng nhẹ.
</details>

### Bậc 3: Phân tích và Chứng minh
3. Cho $$L(N, D) = E + A N^{-\alpha} + B D^{-\beta}$$ với ràng buộc $$6 N D = C$$. Dùng nhân tử Lagrange để chứng minh rằng tại điểm tối ưu $$(N^*, D^*)$$, ta có $$\alpha A (N^*)^{-\alpha} = \beta B (D^*)^{-\beta}$$, từ đó suy ra $$N^* \propto C^{\frac{\beta}{\alpha+\beta}}$$.

<details markdown="1">
<summary>Đáp án</summary>
Thay $$D = \frac{C}{6N}$$ vào $$L$$: $$L(N) = E + A N^{-\alpha} + B \left(\frac{C}{6}\right)^{-\beta} N^{\beta}$$. Lấy đạo hàm theo $$N$$ và đặt bằng 0: $$-\alpha A N^{-\alpha-1} + \beta B \left(\frac{C}{6}\right)^{-\beta} N^{\beta-1} = 0$$. Nhân hai vế với $$N$$ ta được $$\alpha A N^{-\alpha} = \beta B D^{-\beta}$$. Từ đó $$N^{\alpha+\beta} = \frac{\alpha A}{\beta B} \left(\frac{C}{6}\right)^{\beta} \implies N^* \propto C^{\frac{\beta}{\alpha+\beta}}$$.
</details>

### Bậc 4: So sánh và Tư duy phản biện
4. Những thiên lệch phổ biến nào xảy ra khi dùng **LLM-as-a-Judge** (như GPT-4 chấm điểm câu trả lời của mô hình khác), và làm thế nào để kiểm soát chúng?

<details markdown="1">
<summary>Đáp án</summary>
Ba thiên lệch lớn nhất gồm: (1) *position bias* (ưu ái phương án đứng đầu), (2) *verbosity bias* (chấm điểm cao cho câu trả lời dài dòng dù ít thông tin), và (3) *self-enhancement bias* (ưu ái văn phong của chính họ mô hình đó). Cách kiểm soát: hoán đổi vị trí A/B và lấy trung bình, ràng buộc kiểm soát độ dài (*length-controlled win rate*), dùng rubric chấm điểm chi tiết và đối chiếu với tỷ lệ đồng thuận của chuyên gia người.
</details>

### Bậc 5: Khám phá mở rộng
5. Khi các mô hình lý luận (*reasoning models*) sinh chuỗi suy nghĩ dài hàng nghìn token ở thời điểm kiểm tra (*test-time compute scaling*), hãy phân tích sự đánh đổi mới giữa **chi phí tiền huấn luyện**, **chi phí RL sau huấn luyện** và **chi phí suy luận** trên mỗi truy vấn.

## Tóm tắt

<div class="content-box summary-box textbook-block" markdown="1">
- **Scaling Laws:** Hàm mất mát tuân theo $$L(N,D) = E + A N^{-\alpha} + B D^{-\beta}$$; Chinchilla cho điểm tối ưu huấn luyện $$D^* \approx 20 N$$, còn thực tế triển khai thường *over-train* mô hình nhỏ để tiết kiệm chi phí suy luận.
- **Inference:** Prefill là *compute-bound*, Decode là *memory-bandwidth-bound*; GQA/MLA, PagedAttention, Continuous Batching, Quantization và Speculative Decoding là các đòn bẩy chính.
- **Evaluation:** Đánh giá hiện đại phải đa chiều (như HELM), kiểm tra rò rỉ dữ liệu kiểm tra và cảnh giác trước Định luật Goodhart cùng thiên lệch của giám khảo LLM.
</div>

## Tài liệu tham khảo

- Stanford CS336 (Spring 2026), [Lectures 9–12 & Assignment 3: Scaling](https://cs336.stanford.edu/).
- Hoffmann et al., [Training Compute-Optimal Large Language Models (Chinchilla)](https://arxiv.org/abs/2203.15556), 2022.
- Kwon et al., [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180), 2023.
- Leviathan, Kalman & Matias, [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), 2023.
- Liang et al., [Holistic Evaluation of Language Models (HELM)](https://arxiv.org/abs/2211.09110), 2022.
