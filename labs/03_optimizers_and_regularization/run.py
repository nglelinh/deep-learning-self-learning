"""
Lab 03: So sánh SGD, Momentum, RMSProp, Adam & Thí nghiệm Overfitting / L2 / Dropout.
Chạy: python3 labs/03_optimizers_and_regularization/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, output_path


def valley_fn(xy):
    return 0.5 * xy[0] ** 2 + 12.0 * xy[1] ** 2


def valley_grad(xy):
    return np.array([xy[0], 24.0 * xy[1]], dtype=np.float64)


def run_optimizers(steps: int = 80):
    start = np.array([-4.5, 1.2], dtype=np.float64)
    trajs = {}

    # 1. Vanilla SGD
    p = start.copy()
    path = [p.copy()]
    for _ in range(steps):
        p = p - 0.075 * valley_grad(p)
        path.append(p.copy())
    trajs["SGD"] = np.array(path)

    # 2. SGD + Momentum
    p = start.copy()
    v = np.zeros_like(p)
    path = [p.copy()]
    for _ in range(steps):
        v = 0.82 * v + valley_grad(p)
        p = p - 0.035 * v
        path.append(p.copy())
    trajs["Momentum"] = np.array(path)

    # 3. RMSProp
    p = start.copy()
    s = np.zeros_like(p)
    path = [p.copy()]
    for _ in range(steps):
        g = valley_grad(p)
        s = 0.9 * s + 0.1 * (g ** 2)
        p = p - 0.25 * g / (np.sqrt(s) + 1e-8)
        path.append(p.copy())
    trajs["RMSProp"] = np.array(path)

    # 4. Adam (với bias correction)
    p = start.copy()
    m = np.zeros_like(p)
    v = np.zeros_like(p)
    path = [p.copy()]
    for t in range(1, steps + 1):
        g = valley_grad(p)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g ** 2)
        m_hat = m / (1.0 - 0.9 ** t)
        v_hat = v / (1.0 - 0.999 ** t)
        p = p - 0.35 * m_hat / (np.sqrt(v_hat) + 1e-8)
        path.append(p.copy())
    trajs["Adam"] = np.array(path)
    return trajs


def train_mlp_reg(X_tr, y_tr, X_val, y_val, l2: float = 0.0, dropout_p: float = 0.0, epochs: int = 1200):
    rng = np.random.default_rng(12)
    H_dim = 48
    W1 = rng.normal(0, 1.5, size=(1, H_dim))
    b1 = np.zeros((1, H_dim))
    W2 = rng.normal(0, 0.3, size=(H_dim, 1))
    b2 = np.zeros((1, 1))
    tr_hist, val_hist = [], []

    for _ in range(epochs):
        Z1 = X_tr @ W1 + b1
        H = np.tanh(Z1)
        if dropout_p > 0.0:
            mask = (rng.random(H.shape) >= dropout_p).astype(np.float64) / (1.0 - dropout_p)
            H_drop = H * mask
        else:
            mask = np.ones_like(H)
            H_drop = H
        pred = H_drop @ W2 + b2
        tr_loss = float(np.mean((pred - y_tr) ** 2))
        tr_hist.append(tr_loss)

        val_pred = np.tanh(X_val @ W1 + b1) @ W2 + b2
        val_hist.append(float(np.mean((val_pred - y_val) ** 2)))

        dpred = 2.0 * (pred - y_tr) / len(X_tr)
        dW2 = H_drop.T @ dpred + l2 * W2
        db2 = np.sum(dpred, axis=0, keepdims=True)
        dH = (dpred @ W2.T) * mask
        dZ1 = dH * (1.0 - H ** 2)
        dW1 = X_tr.T @ dZ1 + l2 * W1
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        lr = 0.03
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    return (W1, b1, W2, b2), tr_hist, val_hist


def main():
    setup_plot_style()
    print("=== LAB 03: OPTIMIZERS & REGULARIZATION ===")
    trajs = run_optimizers()
    for name, path in trajs.items():
        print(f"  {name:10s} -> điểm cuối = ({path[-1,0]:+.4f}, {path[-1,1]:+.4f}), f = {valley_fn(path[-1]):.6f}")
    assert valley_fn(trajs["Adam"][-1]) < 1e-2

    rng = np.random.default_rng(99)
    X_tr = np.linspace(-3.0, 3.0, 18).reshape(-1, 1)
    y_tr = np.sin(X_tr) + rng.normal(0, 0.25, size=X_tr.shape)
    X_val = np.linspace(-3.0, 3.0, 120).reshape(-1, 1)
    y_val = np.sin(X_val)

    p_over, tr_over, val_over = train_mlp_reg(X_tr, y_tr, X_val, y_val, l2=0.0, dropout_p=0.0)
    p_reg, tr_reg, val_reg = train_mlp_reg(X_tr, y_tr, X_val, y_val, l2=0.02, dropout_p=0.2)
    print(f"  Không Regularization -> val MSE = {val_over[-1]:.4f}")
    print(f"  Có L2 + Dropout      -> val MSE = {val_reg[-1]:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    gx, gy = np.meshgrid(np.linspace(-5.0, 2.0, 120), np.linspace(-1.6, 1.6, 120))
    gz = 0.5 * gx ** 2 + 12.0 * gy ** 2
    axes[0].contour(gx, gy, gz, levels=18, cmap="Greys", alpha=0.6)
    colors = {"SGD": "#dc2626", "Momentum": "#f59e0b", "RMSProp": "#10b981", "Adam": "#2563eb"}
    for name, path in trajs.items():
        axes[0].plot(path[:, 0], path[:, 1], marker="o", markersize=2.5, label=name, color=colors[name])
    axes[0].scatter([0], [0], c="black", marker="*", s=120, zorder=10)
    axes[0].set_title("Quỹ đạo 4 bộ tối ưu trên thung lũng hẹp")
    axes[0].legend(fontsize=8)

    y_over_fit = np.tanh(X_val @ p_over[0] + p_over[1]) @ p_over[2] + p_over[3]
    y_reg_fit = np.tanh(X_val @ p_reg[0] + p_reg[1]) @ p_reg[2] + p_reg[3]
    axes[1].scatter(X_tr, y_tr, c="black", s=28, label="Mẫu train (nhiễu)")
    axes[1].plot(X_val, y_val, "k--", alpha=0.5, label="Hàm thật sin(x)")
    axes[1].plot(X_val, y_over_fit, color="#dc2626", label="Không Reg (Overfit)")
    axes[1].plot(X_val, y_reg_fit, color="#2563eb", linewidth=2, label="L2 + Dropout")
    axes[1].set_title("So sánh đường khớp hồi quy")
    axes[1].legend(fontsize=8)

    axes[2].plot(val_over, color="#dc2626", label="Val MSE (Không Reg)")
    axes[2].plot(val_reg, color="#2563eb", linewidth=2, label="Val MSE (L2 + Dropout)")
    axes[2].set_title("Validation MSE theo Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("MSE")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab03_optimizers_and_regularization.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
