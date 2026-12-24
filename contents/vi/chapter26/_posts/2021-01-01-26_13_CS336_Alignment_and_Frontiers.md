---
layout: post
title: "26-13 CS336 (5/5): Fine-tuning & Alignment — SFT, RLHF, RLVR, Đa phương thức & Bài giảng Dan Fu"
chapter: '26'
order: 14
owner: Deep Learning Course
lang: vi
categories:
- chapter26
---

# Stanford CS336 (5/5): Fine-tuning, Alignment, AI Đa phương thức & Hệ thống Suy luận

Một mô hình tiền huấn luyện (*base model*) chỉ biết dự đoán token tiếp theo theo xác suất văn bản Internet — nó chưa biết cách hội thoại có ích, từ chối yêu cầu nguy hiểm hay tự kiểm chứng chuỗi suy luận toán học nhiều bước. Nhóm kiến thức cuối cùng của **[Stanford CS336 (Spring 2026)](https://cs336.stanford.edu/)** (Bài giảng 15–18 & Assignment 5: Alignment & Reasoning RL) khép lại toàn bộ vòng đời LLM: từ **SFT**, **RLHF/DPO**, **RLVR (GRPO)**, **căn chỉnh hành vi & AI đa phương thức**, cho tới **bài giảng khách mời của Dan Fu** về việc biến điện năng thành trí tuệ ở tầng hệ thống phục vụ thực tế.

<div class="textbook-objectives" markdown="1">
**Mục tiêu học tập (Bài giảng 15–18 & Assignment 5: Alignment & Reasoning RL):**
- Nắm vững **Supervised Fine-Tuning (SFT)**: định dạng hội thoại, mặt nạ mất mát chỉ tính trên phần trả lời và nguyên lý chất lượng hơn số lượng (LIMA).
- Phân biệt rõ **RLHF (PPO / DPO)** dựa trên phản hồi sở thích người dùng và **RLVR (Reinforcement Learning with Verifiable Rewards / GRPO)** dựa trên phần thưởng kiểm chứng được cho toán học và lập trình.
- Hiểu các bài toán **căn chỉnh hành vi** (*Helpful–Harmless–Honest*, *reward hacking*, cân bằng từ chối) và kiến trúc mở rộng sang **AI đa phương thức** (ảnh, âm thanh, video).
- Nắm bắt các ý tưởng hệ thống cốt lõi trong **bài giảng khách mời của Dan Fu** (*Inference: Turning Electricity into Intelligence*): vòng đời của một token, tách rời Prefill/Decode có nhận biết cache, và **megakernels / ThunderKittens**.
</div>

## 1. Bài toán mở đầu

Khi hỏi một mô hình nền vừa tiền huấn luyện xong: *"Hãy giải phương trình $$x^2 - 5x + 6 = 0$$"*, nó có thể sinh tiếp một đề thi khác thay vì giải bài toán, hoặc viết ra câu trả lời sai tự tin nếu gặp bài toán tổ hợp khó. Ngược lại, nếu ta cố dùng một mô hình thưởng học từ đánh giá con người (*Reward Model*) để thưởng cho câu trả lời toán học, mô hình có thể tìm cách **lách thưởng** (*reward hacking*) bằng cách viết lời giải dài dòng, bóng bẩy nhưng sai kết quả.

**Câu hỏi:** Ta phải phối hợp **SFT**, **RLHF/DPO** và **RLVR** như thế nào để vừa định hình giao diện hội thoại an toàn, vừa kích hoạt năng lực suy luận chính xác và mở rộng sang dữ liệu đa phương thức?

## 2. Trực giác và Khám phá

<img src="{{ site.baseurl }}/img/chapter_img/chapter26/cs336_05_alignment_rlvr_vi.svg" alt="Chuỗi hậu huấn luyện LLM từ Base LLM qua SFT tới RLHF/DPO và RLVR/GRPO cùng kiến trúc suy luận tách pha từ bài giảng Dan Fu" style="max-width: 100%; height: auto;" />

*Hình: Chuỗi hậu huấn luyện từ Base LLM qua SFT tới hai nhánh RLHF/DPO và RLVR (GRPO) (trên), cùng kiến trúc suy luận tách pha Prefill/Decode & Megakernels trong bài giảng khách mời của Dan Fu (dưới).*

- **Supervised Fine-Tuning (SFT) — dạy khuôn mẫu giao tiếp:** SFT tinh chỉnh mô hình trên tập cặp `(prompt, response)` chất lượng cao bằng hàm mất mát cross-entropy quen thuộc, nhưng **chỉ tính gradient trên các token phản hồi** (*response-only loss masking*). Như giả thuyết *Superficial Alignment* (LIMA) chỉ ra, tri thức cốt lõi đã hình thành trong tiền huấn luyện; SFT chủ yếu mở khóa phong cách và định dạng hội thoại.
- **RLHF và DPO — học từ sở thích so sánh:** Với các tác vụ mở (viết lách, tóm tắt, an toàn), con người chấm điểm tuyệt đối rất nhiễu nhưng **so sánh cặp** (*$$y_w \succ y_l$$*) lại nhất quán. **PPO** huấn luyện mô hình thưởng $$r_\phi(x, y)$$ theo mô hình Bradley–Terry rồi tối ưu chính sách $$\pi_\theta$$ kèm phạt $$\beta D_{\text{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}})$$ để không trượt quá xa mô hình gốc. **DPO** chứng minh có thể khử hoàn toàn bước huấn luyện mô hình thưởng và tối ưu trực tiếp $$\pi_\theta$$ trên các cặp $$(y_w, y_l)$$.
- **RLVR (Reinforcement Learning with Verifiable Rewards) & GRPO — bước ngoặt của mô hình suy luận:** Trong toán học, lập trình và chứng minh hình thức, ta có **bộ kiểm chứng đúng/sai khách quan** ($$R(x, y) \in \{0, 1\}$$: đáp số khớp, unit test chạy qua, trình biên dịch Lean 4 chấp nhận) — miễn nhiễm với *reward hacking* của mô hình thưởng mờ. Thuật toán **GRPO** (*Group Relative Policy Optimization*) sinh $$G$$ lời giải cho cùng một câu hỏi $$x$$, lấy trung bình và độ lệch chuẩn ngay trong nhóm $$G$$ mẫu làm mốc chuẩn hóa lợi thế (*advantage*), bỏ hẳn mạng *critic* tốn bộ nhớ của PPO.
- **Căn chỉnh hành vi & AI đa phương thức:**
  - *Căn chỉnh hành vi* đòi hỏi cân bằng bộ ba **Hữu ích – Vô hại – Trung thực (HHH)**, tránh từ chối quá đà (*over-refusal*) và phòng chống tấn công tiêm lệnh (*prompt injection / jailbreak*).
  - *AI đa phương thức* (Multimodal LLMs) ánh xạ ảnh (qua Vision Transformer + projector hoặc bộ mã hóa rời rạc VQ) và âm thanh thành các chuỗi token nằm chung không gian nhúng với văn bản, rồi áp dụng cùng quy trình SFT + RL để suy luận xuyên phương thức.
- **Bài giảng khách mời của Dan Fu (UCSD / Together AI — *"Inference: Turning Electricity into Intelligence"*):** Nếu phần lớn CS336 tập trung vào *huấn luyện*, Dan Fu đi sâu vào nửa còn lại quyết định kinh tế học AI: **vòng đời hoàn chỉnh của một token ở tầng phục vụ sản xuất**. Ba điểm nhấn chính gồm:
  1. **Tách rời Prefill–Decode có nhận biết cache (*cache-aware disaggregation*):** Tách cụm GPU chuyên xử lý *prefill* (compute-bound) khỏi cụm chuyên *decode* (memory-bound) và định tuyến yêu cầu theo tiền tố KV-Cache đã có sẵn.
  2. **Chồng lấp kernel và Megakernels (ThunderKittens):** Thay vì gọi hàng trăm kernel CUDA rời rạc chịu độ trễ khởi chạy và đồng bộ HBM, gộp chuỗi tính toán và truyền thông vào các *megakernel* tối ưu hóa trực tiếp theo khối ma trận phần cứng.
  3. **Đồng thiết kế thuật toán – phần cứng (*hardware–algorithm co-design*):** Đánh giá kiến trúc mới (như mô hình lặp tầng, nén trạng thái) theo chi phí thực tế tính bằng *token trên mỗi watt điện*.

## 3. Định nghĩa và Kết quả chính

<div class="textbook-definition" markdown="1">
**Định nghĩa 1 (Mục tiêu SFT và DPO).**
1. **Supervised Fine-Tuning (SFT):** Với cặp $$(x, y)$$ trong đó $$y = (y_1, \dots, y_T)$$ là chuỗi phản hồi:

$$
\mathcal{L}_{\text{SFT}}(\theta) = -\sum_{t=1}^{T} \log \pi_\theta\!\left(y_t \mid x, y_{<t}\right).
$$

2. **Direct Preference Optimization (DPO):** Với bộ ba $$(x, y_w, y_l)$$ ($$y_w$$ được ưa chuộng hơn $$y_l$$) và mô hình tham chiếu $$\pi_{\text{ref}}$$:

$$
\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right].
$$
</div>

<div class="textbook-theorem" markdown="1">
**Kết quả 1 (Group Relative Policy Optimization — GRPO trong RLVR).**
Với mỗi câu hỏi $$x$$, chính sách cũ $$\pi_{\theta_{\text{old}}}$$ lấy mẫu một nhóm $$G$$ chuỗi trả lời $$\{o_1, \dots, o_G\}$$ và nhận phần thưởng kiểm chứng được $$\{r_1, \dots, r_G\}$$. Lợi thế chuẩn hóa theo nhóm (*group-relative advantage*) của mẫu thứ $$i$$ là:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(\{r_1, \dots, r_G\})}{\operatorname{std}(\{r_1, \dots, r_G\}) + \varepsilon}.
$$

Hàm mục tiêu cắt ngưỡng kiểu PPO (không cần mạng value/critic) tối đa hóa:

$$
\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{G}\sum_{i=1}^{G} \frac{1}{\lvert o_i \rvert} \sum_{t=1}^{\lvert o_i \rvert} \min\!\left(\rho_{i,t} \hat{A}_i,\; \operatorname{clip}(\rho_{i,t}, 1-\epsilon, 1+\epsilon)\hat{A}_i\right) - \beta D_{\text{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}}),
$$

trong đó $$\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid x, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid x, o_{i,<t})}$$.
</div>

## 4. Ví dụ minh họa và Tính toán

<div class="textbook-example" markdown="1">
**Ví dụ 1 (Tính lợi thế GRPO trên một nhóm $$G = 4$$ lời giải toán).**
Cho một bài toán trong Assignment 5, mô hình sinh ra $$G = 4$$ lời giải với phần thưởng kiểm chứng nhị phân $$r = (1, 0, 1, 0)$$ (2 lời giải đúng, 2 lời giải sai).

1. **Trung bình nhóm:** $$\mu = \frac{1 + 0 + 1 + 0}{4} = 0.5$$.
2. **Độ lệch chuẩn nhóm:**

$$
\sigma = \sqrt{\frac{(1-0.5)^2 + (0-0.5)^2 + (1-0.5)^2 + (0-0.5)^2}{4}} = \sqrt{0.25} = 0.5.
$$

3. **Lợi thế chuẩn hóa $$\hat{A}_i$$** (bỏ qua $$\varepsilon$$ nhỏ):
   - Với hai lời giải đúng ($$r_i = 1$$): $$\hat{A}_1 = \hat{A}_3 = \frac{1 - 0.5}{0.5} = +1.0$$ (tăng xác suất các bước suy luận dẫn đến đáp án đúng).
   - Với hai lời giải sai ($$r_i = 0$$): $$\hat{A}_2 = \hat{A}_4 = \frac{0 - 0.5}{0.5} = -1.0$$ (giảm xác suất các nhánh suy luận sai).

*Lưu ý quan trọng:* Nếu cả 4 lời giải đều đúng ($$r = (1,1,1,1)$$) hoặc đều sai ($$r = (0,0,0,0)$$), thì $$r_i - \mu = 0 \implies \hat{A}_i = 0$$ và không có tín hiệu gradient. Do đó, lựa chọn độ khó bài toán ở vùng biên năng lực của mô hình (tỷ lệ đúng $$20\text{–}80\%$$) là yếu tố quyết định hiệu quả của RLVR.
</div>

## 5. Ứng dụng

- **CS336 Assignment 5 (Alignment & Reasoning RL):** Sinh viên tự triển khai **SFT** và **GRPO (RLVR)** trên bài toán suy luận toán học (MATH/GSM8K) kèm bộ kiểm chứng đáp án tự động, cùng phần mở rộng tùy chọn cài đặt **DPO** cho căn chỉnh an toàn.
- **Mô hình suy luận và đa phương thức hiện đại:** Cơ chế RLVR/GRPO là động lực cốt lõi đứng sau bước nhảy vọt của các mô hình suy luận (DeepSeek-R1, OpenAI o-series, Gemini Thinking), trong khi kiến trúc phục vụ *cache-aware disaggregation* và kernel hợp nhất theo tinh thần bài giảng Dan Fu giúp giảm mạnh chi phí triển khai thực tế.
- **Liên kết trong khóa học:** Xem thêm chi tiết nền tảng tại [26-03 Căn chỉnh: SFT đến sở thích]({{ site.baseurl }}/contents/vi/chapter26/26_03_Alignment_SFT_to_Preference/).

## 6. Bài tập và mở rộng

### Bậc 1: Tính toán cơ bản
1. Trong GRPO với nhóm $$G = 4$$ mẫu nhận phần thưởng $$r = (1, 0, 0, 0)$$ (chỉ 1 lời giải đúng), tính $$\mu$$, $$\sigma$$ và các lợi thế $$\hat{A}_1, \hat{A}_2$$ (bỏ qua $$\varepsilon$$).

<details markdown="1">
<summary>Đáp án</summary>
$$\mu = 0.25$$. Phương sai $$\sigma^2 = \frac{1}{4}[(0.75)^2 + 3(-0.25)^2] = \frac{0.75}{4} = 0.1875 \implies \sigma = \frac{\sqrt{3}}{4} \approx 0.4330$$. Do đó $$\hat{A}_1 = \frac{0.75}{0.4330} = +\sqrt{3} \approx +1.732$$ và $$\hat{A}_2 = \hat{A}_3 = \hat{A}_4 = \frac{-0.25}{0.4330} = -\frac{1}{\sqrt{3}} \approx -0.577$$.
</details>

### Bậc 2: Hiểu khái niệm
2. Vì sao trong SFT ta phải **đặt mặt nạ mất mát bằng 0** (*loss masking*) trên các token thuộc phần câu hỏi (`prompt`) và chỉ tính cross-entropy trên phần câu trả lời (`response`)?

<details markdown="1">
<summary>Đáp án</summary>
Mục tiêu của SFT là dạy mô hình sinh ra *câu trả lời* tốt khi nhận được câu hỏi, chứ không phải học phân bố sinh câu hỏi của người dùng. Nếu tính mất mát trên cả prompt (đặc biệt khi prompt dài chứa tài liệu RAG hoặc hệ thống hướng dẫn lặp đi lặp lại), gradient bị loãng và mô hình dễ học thuộc văn bản prompt thay vì tối ưu chất lượng phản hồi.
</details>

### Bậc 3: Phân tích và Chứng minh
3. Đặt $$h_\theta = \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}$$ là lề phần thưởng ẩn trong DPO. Tính gradient $$\nabla_\theta \mathcal{L}_{\text{DPO}}$$ và giải thích ý nghĩa của hệ số trọng số $$\sigma(-h_\theta)$$.

<details markdown="1">
<summary>Đáp án</summary>
Vì $$\frac{d}{dz}[-\log \sigma(z)] = -\sigma(-z)$$, theo quy tắc dây chuyền ta có:
$$\nabla_\theta \mathcal{L}_{\text{DPO}} = -\beta\, \sigma(-h_\theta)\,\left[\nabla_\theta \log \pi_\theta(y_w \mid x) - \nabla_\theta \log \pi_\theta(y_l \mid x)\right].$$
Hệ số $$\sigma(-h_\theta) \in (0, 1)$$ đóng vai trò trọng số động: khi mô hình đang xếp sai ($$h_\theta < 0$$, đánh giá $$y_l$$ cao hơn $$y_w$$), $$\sigma(-h_\theta) \to 1$$ tạo bước cập nhật mạnh; khi mô hình đã phân tách rõ ($$h_\theta \gg 0$$), $$\sigma(-h_\theta) \to 0$$ tự động giảm bước cập nhật để tránh quá khớp.
</details>

### Bậc 4: So sánh và Tư duy phản biện
4. So sánh **RLHF (với Reward Model học từ người)** và **RLVR (với bộ kiểm chứng tự động)** về: (a) khả năng chống *reward hacking*, và (b) phạm vi tác vụ áp dụng được.

<details markdown="1">
<summary>Đáp án</summary>
(a) **RLVR** kháng *reward hacking* tốt hơn nhiều vì phần thưởng đến từ kiểm chứng khách quan (trình biên dịch, unit test, đáp số toán học) thay vì hàm xấp xỉ có điểm mù. (b) Tuy nhiên, **RLVR** chỉ áp dụng trực tiếp cho miền có lời giải kiểm chứng được; các tác vụ sáng tạo, hội thoại mở, giọng điệu và an toàn xã hội vẫn cần **RLHF/DPO** hoặc kết hợp mô hình thưởng + quy tắc hiến pháp (*Constitutional AI*).
</details>

### Bậc 5: Khám phá mở rộng
5. Kết hợp bài giảng của Dan Fu với bài **26-11**: hãy phân tích vì sao tách riêng nhóm GPU chạy *prefill* và nhóm GPU chạy *decode* (*prefill–decode disaggregation*) giúp đáp ứng đồng thời hai chỉ tiêu SLA trái ngược nhau là TTFT thấp và TPOT ổn định khi lưu lượng truy cập có prompt dài đột biến.

## Tóm tắt

<div class="content-box summary-box textbook-block" markdown="1">
- **SFT:** Mở khóa khả năng tuân lệnh và định dạng hội thoại với mặt nạ mất mát chỉ trên phần trả lời.
- **RLHF / DPO & RLVR / GRPO:** DPO tối ưu trực tiếp trên cặp sở thích không cần mô hình thưởng, còn **RLVR + GRPO** loại bỏ mạng critic và khai thác phần thưởng kiểm chứng được để mở khóa năng lực suy luận đa bước.
- **Căn chỉnh & Đa phương thức:** Cân bằng bộ ba HHH và ánh xạ ảnh/âm thanh vào chung không gian token giúp mô hình suy luận đa phương thức an toàn.
- **Bài giảng Dan Fu:** Biến điện năng thành trí tuệ ở tầng sản xuất đòi hỏi *cache-aware disaggregation*, *megakernels* (ThunderKittens) và đồng thiết kế thuật toán – phần cứng.
</div>

## Tài liệu tham khảo

- Stanford CS336 (Spring 2026), [Lectures 15–18, Guest Lecture: Dan Fu & Assignment 5](https://cs336.stanford.edu/).
- Ouyang et al., [Training Language Models to Follow Instructions with Human Feedback (InstructGPT)](https://arxiv.org/abs/2203.02155), 2022.
- Rafailov et al., [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290), 2023.
- Shao et al., [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models (GRPO)](https://arxiv.org/abs/2402.03300), 2024.
- DeepSeek-AI, [DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2501.12948), 2025.
