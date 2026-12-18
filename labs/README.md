# Phòng Thực Hành & Debug Deep Learning Từ Đầu (12 Bài Lab Pure NumPy)

![Lộ trình 12 bài Lab Deep Learning](../img/labs/dl_architecture_roadmap.svg)

Thư mục `labs/` được thiết kế riêng để bạn **tự chạy, đặt breakpoint và debug từng dòng ma trận, từng chiều tensor và từng đạo hàm ngược (Backpropagation)** cho toàn bộ các kiến trúc Deep Learning phổ biến — từ **Perceptron** cho tới **Mini-GPT (Transformer), VAE, GAN, GCN và Diffusion**.

## Tại sao dùng thuần NumPy + Matplotlib?
1. **Không hộp đen:** Mọi phép nhân ma trận, `softmax`, `LayerNorm`, `Conv2D`, `BPTT`, `Attention` đều viết tường minh bằng NumPy — đặt breakpoint ở bất kỳ dòng nào trong VS Code đều soi được đúng giá trị từng tensor.
2. **Chạy siêu nhanh trên mọi máy tính:** Không cần GPU hay cài PyTorch/CUDA nặng; toàn bộ 12 bài chạy xong trong chưa tới **15 giây** chỉ với `numpy` và `matplotlib`.
3. **Tự kiểm chứng toán học:** Các bài cốt lõi tích hợp sẵn `check_gradient` (so sánh đạo hàm giải tích với sai phân hữu hạn, sai số $< 10^{-9}$) và tự động sinh hình vẽ trực quan vào thư mục `outputs/` của từng bài.

## Cài đặt nhanh (1 phút)
```bash
pip install -r labs/requirements.txt
python3 labs/run_all.py   # Chạy kiểm tra toàn bộ 12 bài cùng lúc
```

## Lộ trình tự học & debug trong 1 cuối tuần

### Thứ 7 — Nền tảng, Tối ưu, Thị giác & Chuỗi thời gian
| Bài Lab | Kiến trúc / Khái niệm | Liên kết khóa học | Lệnh chạy |
| :--- | :--- | :--- | :--- |
| **[Lab 01](01_perceptron_and_mlp/README.md)** | Perceptron vs MLP 2 lớp (XOR & Decision Boundary) | Chương 02 | `# Mở Notebook tương tác (khuyên dùng để vừa đọc vừa chạy từng cell & xem hình trực tiếp)
jupyter lab labs/01_perceptron_and_mlp/lab.ipynb

# Hoặc chạy script .py để đặt breakpoint debug sâu trong VS Code
python3 labs/01_perceptron_and_mlp/run.py` |
| **[Lab 02](02_autograd_and_backprop/README.md)** | Mini-Autograd Engine (DAG & Backpropagation) | Chương 03 | `python3 labs/02_autograd_and_backprop/run.py` |
| **[Lab 03](03_optimizers_and_regularization/README.md)** | SGD, Momentum, RMSProp, Adam & L2 / Dropout | Chương 09–10 | `python3 labs/03_optimizers_and_regularization/run.py` |
| **[Lab 04](04_cnn_from_scratch/README.md)** | CNN 2D từ đầu (`Conv2D`, `MaxPool2D`, Feature Maps) | Chương 04 | `python3 labs/04_cnn_from_scratch/run.py` |
| **[Lab 05](05_resnet_and_batchnorm/README.md)** | ResNet Skip Connection & LayerNorm (Vanishing Grad) | Chương 04 & 09 | `python3 labs/05_resnet_and_batchnorm/run.py` |
| **[Lab 06](06_rnn_from_scratch/README.md)** | Vanilla RNN, BPTT, Gradient Clipping & Char-RNN | Chương 05 | `python3 labs/06_rnn_from_scratch/run.py` |

### Chủ Nhật — Bộ nhớ dài hạn, Attention, Transformer, Mô hình sinh & Kiến trúc hiện đại
| Bài Lab | Kiến trúc / Khái niệm | Liên kết khóa học | Lệnh chạy |
| :--- | :--- | :--- | :--- |
| **[Lab 07](07_lstm_and_gru/README.md)** | LSTM (4 cổng + Cell State Highway) & GRU | Chương 06 | `python3 labs/07_lstm_and_gru/run.py` |
| **[Lab 08](08_attention_mechanism/README.md)** | Scaled Dot-Product, Causal Mask & Multi-Head Attention | Chương 07 | `python3 labs/08_attention_mechanism/run.py` |
| **[Lab 09](09_mini_transformer_gpt/README.md)** | **Mini-GPT** (Decoder-only Transformer & Autoregressive) | Chương 08 & 26 | `python3 labs/09_mini_transformer_gpt/run.py` |
| **[Lab 10](10_autoencoder_and_vae/README.md)** | Autoencoder vs VAE (Reparameterization Trick & KL) | Chương 12–13 | `python3 labs/10_autoencoder_and_vae/run.py` |
| **[Lab 11](11_gan_from_scratch/README.md)** | GAN 2D (Minimax Game $G$ vs $D$ & Nash Equilibrium) | Chương 14 | `python3 labs/11_gan_from_scratch/run.py` |
| **[Lab 12](12_gnn_and_diffusion_intro/README.md)** | Graph Neural Network (GCN) & Mini Diffusion (DDPM 2D) | Chương 22 & 25 | `python3 labs/12_gnn_and_diffusion_intro/run.py` |

## Mẹo debug hiệu quả bằng VS Code
1. Mở file `run.py` của bài bạn đang học, tìm chú thích `# [BREAKPOINT ...]`, nhấn **F9** để đặt điểm dừng, sau đó nhấn **F5** (Python Debugger).
2. Trong bảng **Watch**, theo dõi `arr.shape`, `arr.min()`, `arr.max()` hoặc gọi hàm có sẵn `inspect_tensor("tên", arr)` từ `labs/common/debug_utils.py`.
3. Sau khi chạy xong, mở file ảnh PNG trong `labs/<tên-lab>/outputs/` để đối chiếu số liệu với đồ thị trực quan, rồi thử chỉnh siêu tham số theo mục **Thử nghiệm nhỏ** trong `README.md` của từng bài!
