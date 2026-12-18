"""
Lab 11: GAN 2D từ đầu bằng pure NumPy — Generator học sinh phân bố parabol y = x^2.
Chạy: python3 labs/11_gan_from_scratch/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, output_path


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -25.0, 25.0)))


def sample_real(batch_size: int, rng):
    x = rng.uniform(-1.5, 1.5, size=(batch_size, 1))
    y = x ** 2 + rng.normal(0, 0.04, size=(batch_size, 1))
    return np.hstack([x, y])


class MLP2:
    """MLP 2 lớp với Adam tích hợp để dùng chung cho cả Generator và Discriminator."""

    def __init__(self, in_d, hid_d, out_d, seed=0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_d) * 0.5, (in_d, hid_d))
        self.b1 = np.zeros((1, hid_d))
        self.W2 = rng.normal(0, np.sqrt(2.0 / hid_d) * 0.5, (hid_d, out_d))
        self.b2 = np.zeros((1, out_d))
        self.m = [np.zeros_like(p) for p in self.params()]
        self.v = [np.zeros_like(p) for p in self.params()]
        self.t = 0

    def params(self):
        return [self.W1, self.b1, self.W2, self.b2]

    def forward(self, x):
        z1 = x @ self.W1 + self.b1
        h = np.tanh(z1)
        out = h @ self.W2 + self.b2
        return out, (x, h)

    def backward(self, dout, cache):
        x, h = cache
        dW2 = h.T @ dout
        db2 = np.sum(dout, axis=0, keepdims=True)
        dh = (dout @ self.W2.T) * (1.0 - h ** 2)
        dW1 = x.T @ dh
        db1 = np.sum(dh, axis=0, keepdims=True)
        dx = dh @ self.W1.T
        return dx, [dW1, db1, dW2, db2]

    def step(self, grads, lr=0.005):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params(), grads)):
            g = np.clip(g, -5.0, 5.0)
            self.m[i] = 0.5 * self.m[i] + 0.5 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * (g * g)
            mh = self.m[i] / (1.0 - 0.5 ** self.t)
            vh = self.v[i] / (1.0 - 0.999 ** self.t)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)


def main():
    setup_plot_style()
    print("=== LAB 11: GAN TỪ ĐẦU (2D PARABOLA MINIMAX GAME) ===")
    rng = np.random.default_rng(42)
    z_dim = 2
    G = MLP2(z_dim, 24, 2, seed=1)
    D = MLP2(2, 24, 1, seed=2)

    d_real_hist, d_fake_hist = [], []
    snapshots = {}
    batch_size = 64

    for step in range(1, 901):
        # --- 1. Huấn luyện Discriminator D ---
        x_real = sample_real(batch_size, rng)
        z = rng.normal(0, 1.0, (batch_size, z_dim))
        x_fake, _ = G.forward(z)

        logit_r, cache_r = D.forward(x_real)
        logit_f, cache_f = D.forward(x_fake)
        p_r, p_f = sigmoid(logit_r), sigmoid(logit_f)

        # BCE loss cho D: max log(D(real)) + log(1 - D(fake))
        d_logit_r = (p_r - 1.0) / batch_size
        d_logit_f = (p_f - 0.0) / batch_size
        _, grads_r = D.backward(d_logit_r, cache_r)
        _, grads_f = D.backward(d_logit_f, cache_f)
        D.step([gr + gf for gr, gf in zip(grads_r, grads_f)], lr=0.006)

        # --- 2. Huấn luyện Generator G (Non-saturating loss: đẩy D(G(z)) -> 1) ---
        z2 = rng.normal(0, 1.0, (batch_size, z_dim))
        x_fake2, cache_g = G.forward(z2)
        logit_g, cache_dg = D.forward(x_fake2)
        p_g = sigmoid(logit_g)

        # [BREAKPOINT 1]: Gradient đi xuyên qua D (không sửa D) về tới G!
        d_logit_g = (p_g - 1.0) / batch_size
        dx_fake2, _ = D.backward(d_logit_g, cache_dg)
        _, grads_g = G.backward(dx_fake2, cache_g)
        G.step(grads_g, lr=0.006)

        d_real_hist.append(float(np.mean(p_r)))
        d_fake_hist.append(float(np.mean(p_f)))

        if step in (1, 300, 900):
            z_vis = rng.normal(0, 1.0, (160, z_dim))
            snapshots[step] = G.forward(z_vis)[0]

    # Kiểm tra chất lượng sinh: điểm giả bám sát parabol y = x^2
    fake_final = snapshots[900]
    parabola_err = float(np.mean(np.abs(fake_final[:, 1] - fake_final[:, 0] ** 2)))
    print(f"  Cuối huấn luyện: D(real)={d_real_hist[-1]:.3f}, D(fake)={d_fake_hist[-1]:.3f}, sai số bám parabol = {parabola_err:.3f}")
    assert parabola_err < 0.35, f"GAN chưa khớp parabol đủ tốt: {parabola_err}"

    real_vis = sample_real(200, rng)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    for idx, step_k in enumerate([1, 900]):
        axes[idx].scatter(real_vis[:, 0], real_vis[:, 1], s=14, alpha=0.5, color="#2563eb", label="Dữ liệu thật (y=x²)")
        axes[idx].scatter(snapshots[step_k][:, 0], snapshots[step_k][:, 1], s=16, alpha=0.75, color="#dc2626", label="Điểm giả G(z)")
        axes[idx].set_xlim(-2.2, 2.2)
        axes[idx].set_ylim(-0.6, 2.8)
        axes[idx].set_title(f"GAN tại bước {step_k}")
        axes[idx].legend(fontsize=8)

    axes[2].plot(d_real_hist, alpha=0.75, color="#2563eb", label="D(real)")
    axes[2].plot(d_fake_hist, alpha=0.75, color="#dc2626", label="D(fake)")
    axes[2].axhline(0.5, color="black", linestyle="--", label="Cân bằng Nash (0.5)")
    axes[2].set_title("Xác suất dự đoán của Discriminator")
    axes[2].set_xlabel("Step")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab11_gan_training.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
