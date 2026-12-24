---
layout: post
title: "26-10 CS336 (2/5): Tối ưu hiệu năng — GPU/TPU, Kernels, Triton & Tính toán song song"
chapter: '26'
order: 11
owner: Deep Learning Course
lang: vi
categories:
- chapter26
---

# Stanford CS336 (2/5): Tối ưu hiệu năng hệ thống cho LLM

Sau khi xây dựng đúng về mặt toán học một mô hình Transformer ở bài **26-09**, bài toán tiếp theo của **[Stanford CS336 (Spring 2026)](https://cs336.stanford.edu/)** (Bài giảng 5–8 & Assignment 2: Systems) là làm sao tận dụng tối đa phần cứng thực tế. Một bản cài đặt PyTorch ngây thơ có thể chậm hơn từ $$5\times$$ đến $$20\times$$ so với bản tối ưu hệ thống — tương đương đốt thêm hàng triệu USD tiền thuê GPU cho cùng một kết quả toán học.

<div class="textbook-objectives" markdown="1">
**Mục tiêu học tập (Bài giảng 5–8 & Assignment 2: Systems):**
- Hiểu kiến trúc phân cấp bộ nhớ của **GPU** (SM, Tensor Cores, SRAM vs. HBM) và **TPU** (Systolic Array / MXU), cùng mô hình **Roofline** để phân biệt tác vụ *compute-bound* và *memory-bound*.
- Nắm vững nguyên lý **Operator Fusion**, viết kernel bằng **Triton** và cách **FlashAttention-2** loại bỏ việc ghi ma trận attention $$O(S^2)$$ ra HBM bằng *tiling* kết hợp *online softmax*.
- Phân tích và lựa chọn chiến lược **tính toán song song** (**DDP**, **ZeRO-1/2/3 / FSDP**, **Tensor Parallelism**, **Pipeline Parallelism**, **Context/Expert Parallelism**) cùng chi phí truyền thông tập thể (`All-Reduce`, `Reduce-Scatter`, `All-Gather`).
</div>

## 1. Bài toán mở đầu

Một GPU NVIDIA H100 SXM5 có thể thực hiện gần $$989\text{ TFLOP/s}$$ ở định dạng `BF16`, nhưng băng thông bộ nhớ HBM3 của nó chỉ đạt $$3.35\text{ TB/s}$$. Điều này nghĩa là mỗi khi đọc $$1$$ byte từ HBM, các nhân Tensor Core có thể thực hiện gần $$300$$ phép tính — nếu bạn chỉ đọc một vector, cộng một hằng số rồi ghi lại ra HBM (như `RMSNorm`, `Softmax`, hay `SiLU`), GPU sẽ dành hơn 95% thời gian chỉ để **chờ dữ liệu**.

Tệ hơn nữa, khi mô hình phình to từ $$7\text{B}$$ lên $$70\text{B}$$ hay $$405\text{B}$$ tham số, toàn bộ trọng số và trạng thái AdamW không thể chứa nổi trên một GPU đơn lẻ.

**Câu hỏi:** Ta phải thiết kế kernel tính toán và chiến lược phân tán trên nhiều GPU như thế nào để biến các thao tác nghẽn băng thông thành tính toán hiệu quả, đồng thời giữ tỷ lệ tận dụng FLOPs (**MFU**) ở mức cao?

## 2. Trực giác và Khám phá

<img src="{{ site.baseurl }}/img/chapter_img/chapter26/cs336_02_systems_parallelism_vi.svg" alt="Phân cấp bộ nhớ GPU (HBM và SRAM), cơ chế Tiling của FlashAttention-2 và chiến lược huấn luyện song song 3D (FSDP, TP, PP)" style="max-width: 100%; height: auto;" />

*Hình: Phân cấp bộ nhớ GPU với cơ chế tiling trên SRAM của FlashAttention-2 (trái) và ba trục tính toán song song phân tán DP/FSDP, TP, PP (phải).*

- **Phân cấp bộ nhớ là chìa khóa của mọi tối ưu GPU:** Trên GPU, bộ nhớ **SRAM** nằm ngay trên chip (vài chục MB tổng cộng, băng thông $$\sim 19\text{–}33\text{ TB/s}$$) nhanh hơn **HBM** (80–192 GB, băng thông $$3.35\text{–}8\text{ TB/s}$$) gấp nhiều lần. Trong khi đó, **TPU** của Google sử dụng mảng tâm thu (*systolic array* — MXU) truyền trực tiếp dữ liệu giữa các phần tử xử lý lân cận mà không cần đọc–ghi thanh ghi trung gian, cực kỳ mạnh cho các phép nhân ma trận lớn đều đặn.
- **Gộp toán tử (Operator Fusion) và Triton:** Khi chạy `y = SiLU(x @ W1) * (x @ W3)` theo kiểu PyTorch từng dòng, mỗi phép toán lại đọc/ghi toàn bộ tensor kích hoạt từ HBM. **Triton** cho phép lập trình viên Python viết các kernel theo khối (*block-level programming*), giữ dữ liệu trung gian hoàn toàn trong SRAM rồi chỉ ghi kết quả cuối một lần ra HBM.
- **FlashAttention-2 — bài tập kinh điển của Assignment 2:** Thay vì tạo ma trận $$S = QK^\top \in \mathbb{R}^{N \times N}$$ khổng lồ trên HBM, FlashAttention chia $$Q, K, V$$ thành các khối nhỏ vừa khít SRAM, tính từng khối một và cập nhật mẫu số softmax lũy tiến (*online softmax*). Kết quả toán học **chính xác 100%**, nhưng bộ nhớ giảm từ $$O(N^2)$$ xuống $$O(N)$$ và tốc độ tăng $$2\text{–}4\times$$.
- **Năm trục tính toán song song (5D Parallelism):**
  1. **Data Parallelism (DP/DDP):** Nhân bản mô hình trên $$P$$ GPU, chia batch dữ liệu; cuối mỗi bước dùng `All-Reduce` đồng bộ gradient.
  2. **ZeRO / FSDP:** Không nhân bản nguyên trạng thái $$16N$$ byte trên mọi GPU mà phân mảnh trạng thái optimizer (ZeRO-1), gradient (ZeRO-2) và cả tham số (ZeRO-3 / FSDP) bằng `All-Gather` và `Reduce-Scatter`.
  3. **Tensor Parallelism (TP):** Cắt từng ma trận trọng số (ví dụ cắt theo cột rồi theo hàng trong MLP/Attention) qua các GPU kết nối bằng NVLink tốc độ cao trong cùng một node.
  4. **Pipeline Parallelism (PP):** Chia các tầng Transformer liên tiếp qua nhiều node; dùng vi-lô (*micro-batching*, lịch **1F1B**) để giảm *pipeline bubble* (thời gian GPU nhàn rỗi).
  5. **Context Parallelism (CP) & Expert Parallelism (EP):** Chia chiều dài ngữ cảnh $$S$$ (Ring Attention) và chia các chuyên gia MoE lên các GPU khác nhau (dùng `All-to-All`).

## 3. Định nghĩa và Kết quả chính

<div class="textbook-definition" markdown="1">
**Định nghĩa 1 (Cường độ số học & Mô hình Roofline).**
Với một phép toán thực hiện $$F$$ FLOPs và di chuyển tổng cộng $$B$$ byte giữa HBM và chip, **cường độ số học** (*arithmetic intensity*) là:

$$
I = \frac{F}{B} \quad (\text{FLOPs/byte}).
$$

Nếu phần cứng có đỉnh tính toán $$\Pi_{\text{peak}}$$ (FLOP/s) và băng thông HBM $$\beta_{\text{mem}}$$ (byte/s), thì hiệu năng đạt được bị chặn trên bởi:

$$
\Pi_{\text{attained}} \le \min\!\left(\Pi_{\text{peak}},\; I \cdot \beta_{\text{mem}}\right).
$$

Ngưỡng chuyển pha (*ridge point*) là $$I^* = \Pi_{\text{peak}} / \beta_{\text{mem}}$$. Phép toán là **memory-bound** nếu $$I < I^*$$ và **compute-bound** nếu $$I \ge I^*$$.
</div>

<div class="textbook-theorem" markdown="1">
**Kết quả 1 (Online Softmax trong FlashAttention).**
Xét hai khối điểm attention $$s^{(1)}, s^{(2)}$$ với giá trị lớn nhất cục bộ $$m_1 = \max(s^{(1)})$$, $$m_2 = \max(s^{(2)})$$ và tổng mũ cục bộ $$\ell_1 = \sum e^{s^{(1)} - m_1}$$, $$\ell_2 = \sum e^{s^{(2)} - m_2}$$. Khi ghép hai khối mà không cần quay lại đọc khối 1 từ HBM, ta cập nhật chính xác:

$$
m_{\text{new}} = \max(m_1, m_2), \qquad \ell_{\text{new}} = e^{m_1 - m_{\text{new}}}\ell_1 + e^{m_2 - m_{\text{new}}}\ell_2,
$$

và đầu ra tích lũy tương ứng:

$$
O_{\text{new}} = \frac{e^{m_1 - m_{\text{new}}}\ell_1 \, O_1 + e^{m_2 - m_{\text{new}}}\ell_2 \, O_2}{\ell_{\text{new}}}.
$$

Trong lượt ngược, thay vì lưu ma trận xác suất $$P \in \mathbb{R}^{N \times N}$$, FlashAttention chỉ lưu vector log-sum-exp $$L \in \mathbb{R}^{N}$$ và tái tính khối attention trong SRAM (*activation recomputation*).
</div>

<div class="textbook-statement" markdown="1">
**Kết quả 2 (Bộ nhớ tĩnh theo từng mức ZeRO trên $$P$$ GPU).**
Với mô hình $$N$$ tham số huấn luyện hỗn hợp độ chính xác (`BF16` trọng số $$2N$$, `BF16` gradient $$2N$$, `FP32` AdamW + master weights $$12N$$):

| Chiến lược | Bộ nhớ tĩnh trên mỗi GPU | Truyền thông trên mỗi bước |
|---|---|---|
| DDP chuẩn | $$16N$$ byte | $$2N$$ (`All-Reduce` gradient) |
| ZeRO-1 (chia optimizer) | $$4N + \frac{12N}{P}$$ byte | $$2N$$ (`Reduce-Scatter` + `All-Gather`) |
| ZeRO-2 (chia optimizer + grad) | $$2N + \frac{14N}{P}$$ byte | $$2N$$ |
| ZeRO-3 / FSDP (chia toàn bộ) | $$\frac{16N}{P}$$ byte | $$3N$$ (thêm `All-Gather` trọng số ở lượt xuôi & ngược) |
</div>

## 4. Ví dụ minh họa và Tính toán

<div class="textbook-example" markdown="1">
**Ví dụ 1 (Tính ngưỡng Roofline trên NVIDIA H100 SXM5).**
H100 SXM5 có $$\Pi_{\text{peak}} = 989\text{ TFLOP/s}$$ (`BF16` Tensor Core) và $$\beta_{\text{mem}} = 3.35\text{ TB/s}$$ (HBM3).

1. **Ngưỡng chuyển pha:**

$$
I^* = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295.2 \text{ FLOPs/byte}.
$$

2. **Kiểm tra phép nhân ma trận vuông $$(M \times M) \cdot (M \times M)$$ ở `BF16` (2 byte/phần tử):**
   - Số FLOPs: $$F = 2M^3$$.
   - Số byte đọc 2 ma trận và ghi 1 ma trận: $$B = 3 \cdot 2M^2 = 6M^2$$.
   - Cường độ số học: $$I = \frac{2M^3}{6M^2} = \frac{M}{3}$$.
   - Để đạt trạng thái *compute-bound* ($$I \ge 295.2$$), ta cần $$M \ge 886$$. Ngược lại, phép nhân ma trận–vector ($$B_{\text{batch}} = 1$$, pha *decode* của LLM) chỉ có $$I \approx 1\text{ FLOP/byte} \ll 295.2$$, hoàn toàn bị nghẽn băng thông HBM.
</div>

<div class="textbook-example" markdown="1">
**Ví dụ 2 (Bộ nhớ trên mỗi GPU với ZeRO-3 cho mô hình $$70\text{B}$$).**
Xét mô hình $$N = 70 \times 10^9$$ tham số trên cụm $$P = 64$$ GPU:
- Tổng bộ nhớ tĩnh: $$16N = 1{,}120\text{ GB}$$.
- Với **ZeRO-1**: mỗi GPU cần $$4N + \frac{12N}{64} = 280 + 13.125 = 293.125\text{ GB}$$ — vẫn tràn GPU $$80\text{ GB}$$.
- Với **ZeRO-3 / FSDP**: mỗi GPU chỉ cần $$\frac{1120}{64} = 17.5\text{ GB}$$ cho trạng thái tĩnh, để lại hơn $$60\text{ GB}$$ cho kích hoạt (*activations*) và bộ đệm truyền thông.
</div>

## 5. Ứng dụng

- **CS336 Assignment 2 (Systems):** Sinh viên trực tiếp dùng Nsight Systems / PyTorch Profiler để đo điểm nghẽn, tự cài đặt **FlashAttention-2 bằng Triton** (cả lượt xuôi và lượt ngược), sau đó xây dựng bộ huấn luyện phân tán DDP tối ưu gom bucket truyền thông và chia mảnh trạng thái tối ưu kiểu ZeRO-1.
- **Triển khai huấn luyện thực tế quy mô lớn:** Trên cụm hàng nghìn GPU (như Llama 3 405B), người ta kết hợp **TP=8** trong nội bộ một node (tận dụng NVLink $$900\text{ GB/s}$$), **PP** và **FSDP/DP** liên node qua InfiniBand, đồng thời chồng lấp (*overlap*) truyền thông với tính toán để đẩy **MFU** lên $$40\text{–}55\%$$.

## 6. Bài tập và mở rộng

### Bậc 1: Tính toán cơ bản
1. Một phép cộng hai vector độ dài $$n$$ ở `FP32` ($$z = x + y$$) thực hiện $$n$$ FLOPs và đọc $$2$$ vector + ghi $$1$$ vector ($$12n$$ byte). Tính cường độ số học $$I$$ và tốc độ đạt được tối đa (theo GFLOP/s) trên GPU có băng thông $$\beta_{\text{mem}} = 3\text{ TB/s}$$.

<details markdown="1">
<summary>Đáp án</summary>
$$I = \frac{n}{12n} = \frac{1}{12} \approx 0.0833\text{ FLOP/byte}$$. Tốc độ tối đa: $$\Pi \le I \cdot \beta_{\text{mem}} = \frac{1}{12} \times 3000 = 250\text{ GFLOP/s}$$ — chưa tới $$0.03\%$$ công suất đỉnh của GPU.
</details>

### Bậc 2: Hiểu khái niệm
2. Tại sao FlashAttention-2 lại thực hiện **nhiều FLOPs hơn** attention chuẩn ở lượt ngược (do phải tính lại khối $$QK^\top$$), nhưng thời gian chạy thực tế vẫn **nhanh hơn đáng kể**?

<details markdown="1">
<summary>Đáp án</summary>
Attention chuẩn bị *memory-bound*: chi phí đọc–ghi ma trận $$N \times N$$ ra HBM chậm hơn rất nhiều so với việc tính lại tích vô hướng ngay trên SRAM tốc độ cao. FlashAttention-2 đổi một lượng nhỏ FLOPs dư thừa để cắt bỏ hàng chục gigabyte lưu lượng HBM, nhờ đó giảm mạnh tổng thời gian thực thi.
</details>

### Bậc 3: Phân tích và Chứng minh
3. Xét lịch Pipeline Parallelism đơn giản gồm $$p$$ tầng (GPU) xử lý $$m$$ vi-lô (*micro-batch*). Chứng minh rằng tỷ lệ thời gian nhàn rỗi (*pipeline bubble fraction*) là $$\frac{p - 1}{m + p - 1}$$, từ đó suy ra điều kiện để *bubble* nhỏ hơn $$10\%$$.

<details markdown="1">
<summary>Đáp án</summary>
Mỗi GPU thực hiện $$m$$ khối xuôi và $$m$$ khối ngược (tổng thời gian hữu ích $$2m$$ đơn vị). Tổng thời gian trôi qua từ lúc vi-lô 1 bắt đầu xuôi đến khi kết thúc ngược trên GPU đầu là $$2(m + p - 1)$$ đơn vị. Tỷ lệ nhàn rỗi là $$\frac{2(m + p - 1) - 2m}{2(m + p - 1)} = \frac{p - 1}{m + p - 1}$$. Để tỷ lệ này $$< 0.1$$, ta cần $$m > 9(p - 1)$$.
</details>

### Bậc 4: So sánh và Tư duy phản biện
4. Tại sao **Tensor Parallelism (TP)** thường chỉ giới hạn trong phạm vi một node (ví dụ $$8$$ GPU qua NVLink) thay vì trải rộng trên nhiều node qua mạng InfiniBand/Ethernet?

<details markdown="1">
<summary>Đáp án</summary>
TP đòi hỏi hai phép `All-Reduce` đồng bộ hóa kích hoạt trên **mỗi tầng Transformer** (một sau Attention, một sau MLP) nằm ngay trên đường găng (*critical path*) của lượt xuôi và lượt ngược. Độ trễ thấp và băng thông cực lớn của NVLink ($$\sim 900\text{ GB/s}$$) mới đáp ứng nổi; nếu chạy qua mạng liên node chậm hơn nhiều lần, chi phí chờ truyền thông sẽ áp đảo toàn bộ lợi ích song song.
</details>

### Bậc 5: Khám phá mở rộng
5. Khi ngữ cảnh mở rộng lên $$S = 1{,}000{,}000$$ token, ngay cả FlashAttention-2 trên một GPU cũng không đủ VRAM chứa các kích hoạt và KV của chuỗi dài. Hãy tìm hiểu cách **Ring Attention** (Context Parallelism) chồng lấp việc truyền các khối $$K, V$$ theo vòng tròn với phép tính FlashAttention trên từng GPU.

## Tóm tắt

<div class="content-box summary-box textbook-block" markdown="1">
- **Roofline & Phần cứng:** Phép toán bị nghẽn bởi băng thông HBM khi $$I < \Pi_{\text{peak}} / \beta_{\text{mem}}$$; tối ưu LLM xoay quanh việc giữ dữ liệu trong SRAM lâu nhất có thể.
- **Kernels & Triton:** Operator fusion và **FlashAttention-2** (tiling + online softmax) cắt giảm bộ nhớ attention từ $$O(N^2)$$ xuống $$O(N)$$ và tăng tốc $$2\text{–}4\times$$.
- **Tính toán song song:** Kết hợp **TP** (trong node), **FSDP/ZeRO-3** (phân mảnh $$16N/P$$ byte), **PP** (giữa các node với vi-lô 1F1B) và **CP/EP** là công thức tiêu chuẩn để huấn luyện LLM quy mô lớn.
</div>

## Tài liệu tham khảo

- Stanford CS336 (Spring 2026), [Lectures 5–8 & Assignment 2: Systems](https://cs336.stanford.edu/).
- Dao, [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691), 2023.
- Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054), 2020.
- Shoeybi et al., [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053), 2019.
