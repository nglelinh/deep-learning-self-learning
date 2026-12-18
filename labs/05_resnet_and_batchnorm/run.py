"""
Lab 05: Thực nghiệm Vanishing Gradient trên mạng 20 lớp: Plain vs ResNet vs ResNet+LayerNorm.
Chạy: python3 labs/05_resnet_and_batchnorm/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, output_path


def layernorm_forward(x, eps: float = 1e-5):
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    x_hat = (x - mean) / np.sqrt(var + eps)
    return x_hat, (x, mean, var, x_hat, eps)


def layernorm_backward(dout, cache):
    x, mean, var, x_hat, eps = cache
    D = x.shape[-1]
    inv_std = 1.0 / np.sqrt(var + eps)
    dx = (1.0 / D) * inv_std * (
        D * dout
        - np.sum(dout, axis=-1, keepdims=True)
        - x_hat * np.sum(dout * x_hat, axis=-1, keepdims=True)
    )
    return dx


def measure_gradient_flow(depth: int = 20, dim: int = 32, mode: str = "plain", seed: int = 42):
    """Đo chuẩn gradient của trọng số W_l ở từng lớp l = 1..depth."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1.0, size=(16, dim))
    target = rng.normal(0, 1.0, size=(16, dim))

    # Khởi tạo nhỏ để thấy rõ hiệu ứng suy giảm gradient khi thiếu skip connection
    weights = [rng.normal(0, 0.55 / np.sqrt(dim), size=(dim, dim)) for _ in range(depth)]

    # Forward
    caches = []
    h = X
    for l in range(depth):
        h_in = h
        ln_cache = None
        if mode == "resnet_ln":
            h_norm, ln_cache = layernorm_forward(h_in)
        else:
            h_norm = h_in
        z = h_norm @ weights[l]
        a = np.tanh(z)
        if mode == "plain":
            h = a
        else:
            # Kết nối tắt Residual: y = x + F(x)
            h = h_in + 0.5 * a
        caches.append((h_in, h_norm, ln_cache, a))

    # MSE Loss ở đầu ra
    dh = 2.0 * (h - target) / h.size
    grad_norms = []

    # [BREAKPOINT 1]: Theo dõi dh khi truyền ngược từ lớp cuối (l=19) về lớp đầu (l=0)
    for l in reversed(range(depth)):
        h_in, h_norm, ln_cache, a = caches[l]
        if mode == "plain":
            da = dh
            dh_skip = 0.0
        else:
            da = 0.5 * dh
            dh_skip = dh  # Đường cao tốc gradient đi thẳng qua phép cộng!

        dz = da * (1.0 - a ** 2)
        dW = h_norm.T @ dz
        grad_norms.append(float(np.linalg.norm(dW)))

        dh_norm = dz @ weights[l].T
        if mode == "resnet_ln":
            dh_branch = layernorm_backward(dh_norm, ln_cache)
        else:
            dh_branch = dh_norm
        dh = dh_skip + dh_branch

    grad_norms.reverse()
    return np.array(grad_norms)


def main():
    setup_plot_style()
    print("=== LAB 05: RESNET SKIP CONNECTION & LAYERNORM ===")
    depth = 20
    g_plain = measure_gradient_flow(depth, mode="plain")
    g_res = measure_gradient_flow(depth, mode="resnet")
    g_res_ln = measure_gradient_flow(depth, mode="resnet_ln")

    print(f"  Lớp 1  (đầu mạng) -> Plain: {g_plain[0]:.2e} | ResNet: {g_res[0]:.2e} | ResNet+LN: {g_res_ln[0]:.2e}")
    print(f"  Lớp 20 (cuối mạng)-> Plain: {g_plain[-1]:.2e} | ResNet: {g_res[-1]:.2e} | ResNet+LN: {g_res_ln[-1]:.2e}")
    assert g_res[0] > g_plain[0] * 100.0, "ResNet phải truyền gradient về lớp 1 tốt hơn Plain Net nhiều bậc!"

    layers = np.arange(1, depth + 1)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.semilogy(layers, g_plain, "o--", color="#dc2626", label="Plain Net (20 lớp — Vanishing Gradient)")
    ax.semilogy(layers, g_res, "s-", color="#2563eb", linewidth=2, label="ResNet (y = x + 0.5*F(x))")
    ax.semilogy(layers, g_res_ln, "^-", color="#059669", linewidth=2, label="Pre-LayerNorm ResNet")
    ax.set_title("Độ lớn Gradient theo từng lớp (thang Log) — Mạng sâu 20 lớp")
    ax.set_xlabel("Chỉ số lớp (1 = gần đầu vào, 20 = gần hàm Loss)")
    ax.set_ylabel("Chuẩn Gradient ||dL/dW_l||_2 (log)")
    ax.set_xticks(layers)
    ax.legend()

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab05_vanishing_gradient_resnet.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
