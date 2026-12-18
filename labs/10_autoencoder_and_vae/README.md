# Lab 10 — Autoencoder & Variational Autoencoder (VAE)

**Liên kết lý thuyết:** Chương 12 (*Autoencoder*) & Chương 13 (*Variational Autoencoder — VAE*).

## 1. Bạn sẽ hiểu được gì sau khi chạy & debug bài này?
- **Autoencoder (AE):** Nén dữ liệu $x \in \mathbb{R}^6$ qua cổ chai ẩn $z \in \mathbb{R}^2$ rồi tái tạo $\hat{x}$. Điểm yếu: không gian ẩn có thể bị rời rạc, khó lấy mẫu ngẫu nhiên để sinh dữ liệu mới.
- **Variational Autoencoder (VAE):** Thay vì mã hóa thành 1 điểm $z$, Encoder xuất ra **phân bố chuẩn** $(\mu, \log \sigma^2)$.
- **Reparameterization Trick:** $z = \mu + \sigma \odot \epsilon$ với $\epsilon \sim \mathcal{N}(0, I)$ giúp tách tính ngẫu nhiên ra ngoài để Backpropagation vẫn truyền đạo hàm được về $\mu$ và $\log \sigma^2$!
- Hàm mất mát **ELBO** $= \text{Reconstruction Loss} + \beta \cdot D_{\text{KL}}\!\big(\mathcal{N}(\mu, \sigma^2) \,\|\, \mathcal{N}(0, I)\big)$.

## 2. Chạy & các điểm nên đặt Breakpoint để debug
```bash
python3 labs/10_autoencoder_and_vae/run.py
```
1. Đặt breakpoint ở dòng tính `z = mu + std * eps` và dòng `d_kl_dmu`, `d_kl_dlogvar`: xem lực kéo của KL Divergence kéo toàn bộ cụm điểm về quanh gốc tọa độ $\mathcal{N}(0, I)$.
2. Mở hình `outputs/lab10_ae_vs_vae.png` để so sánh không gian ẩn 2D của AE (rời rạc) với VAE (liên tục, tròn trịa quanh gốc).
