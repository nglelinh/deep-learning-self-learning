# Lab 12 — Kiến Trúc Hiện Đại: Graph Neural Network (GCN) & Mini Diffusion (DDPM 2D)

**Liên kết lý thuyết:** Chương 22 (*Mạng Neuron Đồ thị — GNN*) & Chương 25 (*Chủ đề Nâng cao — Diffusion*).

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- **Phần A — Graph Convolutional Network (GCN):**
  - Cách truyền tin giữa các nút láng giềng (**Message Passing**): $H^{(l+1)} = \text{ReLU}(\hat{A} H^{(l)} W^{(l)})$ với ma trận kề chuẩn hóa $\hat{A} = \tilde{D}^{-1/2} \tilde{A} \tilde{D}^{-1/2}$ ($\tilde{A} = A + I$).
  - Chỉ cần gắn nhãn đúng **2 nút** (1 nút mỗi cộng đồng), GCN tự lan truyền thông tin qua các cạnh để phân loại chính xác toàn bộ **16 nút** trong đồ thị!
- **Phần B — Mini Diffusion (DDPM 2D):**
  - **Forward process:** Thêm nhiễu Gaussian từng bước theo lịch $\beta_t$ cho đến khi dữ liệu (2 cụm 2D) tan thành nhiễu trắng $\mathcal{N}(0, I)$.
  - **Reverse process (Denoising):** Huấn luyện mạng dự đoán nhiễu $\epsilon_\theta(x_t, t)$ rồi khử nhiễu ngược từ $t = T \to 0$ để tái sinh dữ liệu từ nhiễu trắng!

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/12_gnn_and_diffusion_intro/run.py
```
1. Đặt breakpoint ở dòng `A_hat = D_inv_sqrt @ A_tilde @ D_inv_sqrt`: kiểm tra tính chất trung bình có trọng số các láng giềng của ma trận $\hat{A}$.
2. Đặt breakpoint ở vòng lặp `reverse_sample` của Diffusion: quan sát đám mây điểm ngẫu nhiên dần co tụ về đúng 2 cụm mục tiêu khi $t$ giảm từ $T-1 \to 0$.
