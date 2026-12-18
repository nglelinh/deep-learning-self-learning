"""
Lab 12: Graph Convolutional Network (GCN) & Mini DDPM Diffusion (2D) bằng pure NumPy.
Chạy: python3 labs/12_gnn_and_diffusion_intro/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, output_path


def run_gcn_demo():
    """GCN 2 lớp phân loại bán giám sát đồ thị 2 cộng đồng (16 nút, chỉ biết nhãn 2 nút)."""
    rng = np.random.default_rng(42)
    N = 16
    A = np.zeros((N, N))
    # Cộng đồng 0: nút 0..7; Cộng đồng 1: nút 8..15; 2 cầu nối giữa hai cộng đồng
    for i in range(8):
        for j in range(i + 1, 8):
            if rng.random() < 0.65:
                A[i, j] = A[j, i] = 1.0
    for i in range(8, 16):
        for j in range(i + 1, 16):
            if rng.random() < 0.65:
                A[i, j] = A[j, i] = 1.0
    A[3, 11] = A[11, 3] = 1.0
    A[6, 9] = A[9, 6] = 1.0

    # Chuẩn hóa ma trận kề: A_hat = D^{-1/2} (A + I) D^{-1/2}
    A_tilde = A + np.eye(N)
    deg = np.sum(A_tilde, axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
    A_hat = D_inv_sqrt @ A_tilde @ D_inv_sqrt

    X = np.eye(N)  # Đặc trưng one-hot từng nút (không biết trước cộng đồng!)
    y_true = np.array([0] * 8 + [1] * 8)
    labeled_idx = np.array([0, 15])  # Chỉ cho biết nhãn đúng 2 nút!

    W1 = rng.normal(0, 0.4, (N, 8))
    W2 = rng.normal(0, 0.4, (8, 2))

    for _ in range(300):
        # Forward 2 lớp GCN
        H1_pre = A_hat @ X @ W1
        H1 = np.maximum(0.0, H1_pre)
        logits = A_hat @ H1 @ W2

        # Softmax Cross-Entropy CHỈ tính trên 2 nút có nhãn
        sub = logits[labeled_idx]
        sub -= np.max(sub, axis=1, keepdims=True)
        probs = np.exp(sub) / np.sum(np.exp(sub), axis=1, keepdims=True)

        dlogits = np.zeros_like(logits)
        dsub = probs.copy()
        dsub[np.arange(len(labeled_idx)), y_true[labeled_idx]] -= 1.0
        dlogits[labeled_idx] = dsub / len(labeled_idx)

        # Backward 2 lớp GCN
        dW2 = (A_hat @ H1).T @ dlogits
        dH1 = (A_hat.T @ dlogits @ W2.T) * (H1_pre > 0)
        dW1 = (A_hat @ X).T @ dH1

        W1 -= 0.3 * dW1
        W2 -= 0.3 * dW2

    preds = np.argmax(A_hat @ np.maximum(0.0, A_hat @ X @ W1) @ W2, axis=1)
    acc = float(np.mean(preds == y_true))
    print(f"  [GCN] Chỉ dùng 2 nút có nhãn -> Phân loại đúng {acc*100:.1f}% toàn bộ 16 nút!")
    assert acc >= 0.875, f"GCN accuracy thấp: {acc}"
    return A, y_true, preds


def run_mini_diffusion_demo():
    """Mini DDPM 2D: Học khử nhiễu từ Gaussian N(0, I) về phân bố 2 cụm 2D."""
    rng = np.random.default_rng(7)
    T = 20
    betas = np.linspace(0.02, 0.25, T)
    alphas = 1.0 - betas
    alpha_bars = np.cumprod(alphas)

    # Dữ liệu thật: 2 cụm tâm (-2, 0) và (+2, 0)
    def sample_x0(n):
        signs = rng.choice([-1.0, 1.0], size=(n, 1))
        return np.hstack([2.0 * signs, np.zeros((n, 1))]) + rng.normal(0, 0.22, (n, 2))

    # Mạng dự đoán nhiễu eps_theta(x_t, t/T): 3 -> 32 -> 2
    W1 = rng.normal(0, 0.4, (3, 32)); b1 = np.zeros((1, 32))
    W2 = rng.normal(0, 0.2, (32, 2)); b2 = np.zeros((1, 2))
    m = [np.zeros_like(p) for p in (W1, b1, W2, b2)]
    v = [np.zeros_like(p) for p in (W1, b1, W2, b2)]

    for step in range(1, 801):
        x0 = sample_x0(128)
        t_idx = rng.integers(0, T, size=128)
        eps = rng.normal(0, 1.0, size=x0.shape)
        ab = alpha_bars[t_idx][:, None]
        # Forward noising đóng kín: x_t = sqrt(alpha_bar_t)*x0 + sqrt(1 - alpha_bar_t)*eps
        x_t = np.sqrt(ab) * x0 + np.sqrt(1.0 - ab) * eps
        inp = np.hstack([x_t, (t_idx / T)[:, None]])

        h = np.tanh(inp @ W1 + b1)
        eps_pred = h @ W2 + b2

        d_out = 2.0 * (eps_pred - eps) / eps.size
        dW2 = h.T @ d_out; db2 = np.sum(d_out, axis=0, keepdims=True)
        dh = (d_out @ W2.T) * (1.0 - h ** 2)
        dW1 = inp.T @ dh; db1 = np.sum(dh, axis=0, keepdims=True)

        for i, (p, g) in enumerate(zip([W1, b1, W2, b2], [dW1, db1, dW2, db2])):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * (g * g)
            mh = m[i] / (1.0 - 0.9 ** step)
            vh = v[i] / (1.0 - 0.999 ** step)
            p -= 0.015 * mh / (np.sqrt(vh) + 1e-8)

    # Reverse Sampling từ nhiễu trắng x_T ~ N(0, I) về x_0
    x = rng.normal(0, 1.0, size=(200, 2))
    x_noise = x.copy()
    for t in reversed(range(T)):
        inp = np.hstack([x, np.full((len(x), 1), t / T)])
        eps_hat = np.tanh(inp @ W1 + b1) @ W2 + b2
        alpha_t = alphas[t]
        ab_t = alpha_bars[t]
        mean = (1.0 / np.sqrt(alpha_t)) * (x - ((1.0 - alpha_t) / np.sqrt(1.0 - ab_t)) * eps_hat)
        if t > 0:
            x = mean + np.sqrt(betas[t]) * rng.normal(0, 1.0, size=x.shape)
        else:
            x = mean

    # Kiểm tra các điểm sinh ra đã tách thành 2 cụm gần (-2,0) và (+2,0)
    dist_to_nearest_mode = np.minimum(
        np.linalg.norm(x - np.array([-2.0, 0.0]), axis=1),
        np.linalg.norm(x - np.array([ 2.0, 0.0]), axis=1),
    )
    mean_dist = float(np.mean(dist_to_nearest_mode))
    print(f"  [Diffusion] Khoảng cách trung bình từ điểm sinh tới 2 cụm mục tiêu = {mean_dist:.3f}")
    assert mean_dist < 0.75, f"Diffusion hội tụ chưa đủ gần 2 cụm: {mean_dist}"
    return sample_x0(200), x_noise, x


def main():
    setup_plot_style()
    print("=== LAB 12: GNN (GCN) & MINI DIFFUSION (DDPM 2D) ===")
    A, y_true, preds = run_gcn_demo()
    x_real, x_noise, x_gen = run_mini_diffusion_demo()

    # Vẽ đồ thị GCN + quá trình Diffusion
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    # Bố trí 16 nút thành 2 vòng tròn đại diện 2 cộng đồng
    ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    pos = np.vstack([
        np.c_[-1.5 + 0.8 * np.cos(ang), 0.8 * np.sin(ang)],
        np.c_[ 1.5 + 0.8 * np.cos(ang), 0.8 * np.sin(ang)],
    ])
    for i in range(16):
        for j in range(i + 1, 16):
            if A[i, j] > 0:
                axes[0].plot([pos[i, 0], pos[j, 0]], [pos[i, 1], pos[j, 1]], color="#cbd5e1", linewidth=1, zorder=1)
    colors = ["#2563eb" if p == 0 else "#dc2626" for p in preds]
    axes[0].scatter(pos[:, 0], pos[:, 1], c=colors, s=110, edgecolors="black", zorder=3)
    axes[0].scatter(pos[[0, 15], 0], pos[[0, 15], 1], s=220, facecolors="none", edgecolors="#f59e0b", linewidths=2.5, zorder=4, label="2 nút có nhãn")
    axes[0].set_title("GCN Message Passing (2 nút nhãn -> 16 nút)")
    axes[0].axis("off")
    axes[0].legend(fontsize=8, loc="lower center")

    axes[1].scatter(x_noise[:, 0], x_noise[:, 1], s=14, alpha=0.6, color="#64748b", label="Nhiễu trắng x_T ~ N(0,I)")
    axes[1].set_xlim(-3.5, 3.5); axes[1].set_ylim(-3.0, 3.0)
    axes[1].set_title("Diffusion: Điểm khởi đầu (Nhiễu trắng)")
    axes[1].legend(fontsize=8)

    axes[2].scatter(x_real[:, 0], x_real[:, 1], s=14, alpha=0.4, color="#2563eb", label="Dữ liệu thật (2 cụm)")
    axes[2].scatter(x_gen[:, 0], x_gen[:, 1], s=16, alpha=0.75, color="#059669", label="Sinh bởi Reverse DDPM")
    axes[2].set_xlim(-3.5, 3.5); axes[2].set_ylim(-3.0, 3.0)
    axes[2].set_title("Diffusion: Kết quả sau khử nhiễu ngược")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab12_gnn_and_diffusion.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
