---
layout: post
title: "01-97 Bộ Lab Thực Hành & Debug Từ Đầu (12 Kiến Trúc)"
chapter: '01'
order: 10
owner: Deep Learning Course
lang: vi
categories:
- chapter01
---

Đọc công thức giúp bạn biết *cái gì* đang xảy ra, nhưng **tự chạy từng dòng code, đặt breakpoint trong debugger và soi từng tensor, từng gradient** mới giúp bạn thực sự hiểu *tại sao* một kiến trúc Deep Learning hoạt động—và tại sao nó hỏng khi thiếu một thành phần cốt lõi (như hàm kích hoạt phi tuyến, kết nối tắt Residual, cổng nhớ LSTM hay hệ số chia $$\frac{1}{\sqrt{d_k}}$$ trong Attention).

Bộ **12 bài Lab thực hành** trong thư mục [`labs/`](https://github.com/nglelinh/deep-learning-self-learning/tree/main/labs) được viết hoàn toàn bằng **Python thuần + NumPy + Matplotlib** (không cần cài PyTorch hay GPU). Mọi lớp mạng, lan truyền xuôi (*forward pass*), lan truyền ngược (*backpropagation*) và kiểm tra đạo hàm số (*numerical gradient check*) đều mở trong suốt để bạn có thể đặt breakpoint ở bất kỳ phép nhân ma trận nào.

<figure style="text-align: center; margin: 1.5rem 0;">
  <img src="{{ site.baseurl }}/img/labs/dl_architecture_roadmap.svg" alt="Lộ trình 12 bài Lab thực hành các kiến trúc Deep Learning" style="max-width: 100%; height: auto; border-radius: 10px; border: 1px solid #e2e8f0;" />
  <figcaption style="margin-top: 0.5rem; font-size: 0.92rem; color: #475569;"><em>Bản đồ 12 bài Lab thực hành: từ Perceptron, Autograd đến CNN, ResNet, RNN/LSTM, Transformer/GPT, VAE, GAN, GNN và Diffusion.</em></figcaption>
</figure>

## Khởi chạy nhanh (2 phút)

```bash
git clone https://github.com/nglelinh/deep-learning-self-learning.git
cd deep-learning-self-learning
pip install -r labs/requirements.txt

# Chạy kiểm thử toàn bộ 12 bài lab (~18 giây)
python3 labs/run_all.py

# Mở Jupyter Notebook tương tác (vừa đọc công thức, vừa chạy từng cell & xem biểu đồ inline)
jupyter lab labs/01_perceptron_and_mlp/lab.ipynb

# Hoặc chạy script .py khi cần đặt breakpoint debug sâu trong VS Code
python3 labs/01_perceptron_and_mlp/run.py
```

Mỗi thư mục `labs/XX_*/` gồm 4 thành phần:
- `README.md`: giải thích trực quan, sơ đồ kích thước tensor, **điểm đặt breakpoint gợi ý** và các thí nghiệm nhỏ nên thử sửa.
- `lab.ipynb`: Jupyter Notebook tương tác chia sẵn theo từng cell (kèm giải thích, đầu ra và hình vẽ inline) — khuyên dùng khi học lần đầu.
- `run.py`: mã nguồn NumPy tự chứa, có sẵn kiểm tra đạo hàm số (`assert rel_err < 1e-6`) và tự động vẽ hình minh họa.
- `outputs/*.png`: biểu đồ trực quan (ranh giới quyết định, dòng chảy gradient, bản đồ đặc trưng CNN, ma trận Attention, phân bố sinh dữ liệu GAN/Diffusion...).

## Lộ trình 12 bài Lab theo chương học

| Lab | Thư mục | Chương liên quan | Khái niệm & Kiến trúc trọng tâm | Biểu đồ sinh ra |
| :--- | :--- | :--- | :--- | :--- |
| **01** | `01_perceptron_and_mlp` | Ch. 02 | Perceptron tuyến tính vs MLP 2 lớp giải XOR | Ranh giới quyết định XOR & đường loss |
| **02** | `02_autograd_and_backprop` | Ch. 03 | Tự viết Mini-Autograd (đồ thị tính toán DAG + topological sort) | Đồ thị hội tụ trên dữ liệu 2 vòng tròn |
| **03** | `03_optimizers_and_regularization` | Ch. 09–10 | SGD, Momentum, RMSProp, Adam; L2 & Inverted Dropout | Quỹ đạo hội tụ trên thung lũng hẹp & Overfitting |
| **04** | `04_cnn_from_scratch` | Ch. 04 | Conv2D, ReLU, MaxPool2D, backprop theo bộ lọc | Bộ lọc học được & Feature Maps 8$$\times$$8 |
| **05** | `05_resnet_and_batchnorm` | Ch. 04, 09 | Mạng 20 lớp Plain vs ResNet vs Pre-LN ResNet | Suy giảm gradient qua 20 tầng |
| **06** | `06_rnn_from_scratch` | Ch. 05 | Vanilla RNN, BPTT, Gradient Clipping, Char-RNN | Độ lớn gradient theo thời gian & sinh chuỗi |
| **07** | `07_lstm_and_gru` | Ch. 06 | 4 cổng LSTM + đường cao tốc Cell State $$c_t$$ & GRU | So sánh giữ gradient ở $$T=30$$ & độ mở cổng |
| **08** | `08_attention_mechanism` | Ch. 07 | Scaled Dot-Product, Causal Mask, Multi-Head Attention | Heatmap Attention & entropy khi chia $$\sqrt{d_k}$$ |
| **09** | `09_mini_transformer_gpt` | Ch. 08 | Mini-GPT (Pre-LN Decoder-only Transformer) + sinh tự hồi quy | Loss huấn luyện & Attention Head theo tầng |
| **10** | `10_autoencoder_and_vae` | Ch. 12–13 | Autoencoder vs VAE (Reparameterization Trick + KL) | Không gian ẩn 2D & mẫu sinh mới |
| **11** | `11_gan_from_scratch` | Ch. 14 | Trò chơi Minimax Generator vs Discriminator trên $$y = x^2$$ | Phân bố mẫu thật/giả & xác suất $$D(x)$$ |
| **12** | `12_gnn_and_diffusion_intro` | Ch. 22 & GenAI | 2-layer GCN Message Passing & Mini DDPM 2D | Phân loại đồ thị & quá trình khử nhiễu ngược |

## Gợi ý lịch tự học cuối tuần

- **Thứ 7 — Nền tảng & Không gian/Chuỗi (Labs 01–06):** Tập trung vào cách đạo hàm truyền ngược qua lớp tuyến tính, tích chập, kết nối tắt Residual và chuỗi thời gian BPTT.
- **Chủ Nhật — Kiến trúc Hiện đại & Mô hình Sinh (Labs 07–12):** Đi từ LSTM/Attention sang Mini-GPT tự hồi quy, sau đó khám phá 3 nhánh mô hình sinh lớn (VAE, GAN, Diffusion) và mạng đồ thị GCN.

## Quy trình Debug 4 bước trong VS Code

1. Mở file `run.py` của bài lab hiện tại và đọc nhanh mục **Điểm đặt breakpoint** trong `README.md` đi kèm.
2. Đặt breakpoint ngay sau dòng tính `forward` và dòng tính `backward` (hoặc ngay tại dòng `inspect_tensor(...)`).
3. Nhấn `F5` (Debug Python File), mở **Variables** và **Watch** để kiểm tra 3 thứ: **shape** của tensor, **min/max/mean/std** (phát hiện bão hòa hoặc bùng nổ), và **norm của gradient**.
4. Thử thực hiện 1–2 **thí nghiệm phá vỡ có kiểm soát** (ví dụ: bỏ $$\frac{1}{\sqrt{d_k}}$$ ở Lab 08, bỏ skip connection ở Lab 05, hoặc tắt gradient clipping ở Lab 06) để thấy ngay hậu quả trên đồ thị đầu ra.
