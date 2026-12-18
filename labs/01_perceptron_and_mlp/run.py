"""
Lab 01: Perceptron 1 lớp vs MLP 2 lớp trên bài toán XOR (pure NumPy).
Chạy: python3 labs/01_perceptron_and_mlp/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, inspect_tensor, numerical_gradient, check_gradient, output_path


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def bce_loss(y_hat: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-12
    y_hat = np.clip(y_hat, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(y_hat) + (1.0 - y) * np.log(1.0 - y_hat)))


def train_perceptron(X: np.ndarray, y: np.ndarray, lr: float = 0.5, epochs: int = 1000):
    rng = np.random.default_rng(42)
    W = rng.normal(0, 0.5, size=(2, 1))
    b = np.zeros((1, 1))
    losses = []
    for _ in range(epochs):
        y_hat = sigmoid(X @ W + b)
        losses.append(bce_loss(y_hat, y))
        dZ = (y_hat - y) / len(X)
        W -= lr * (X.T @ dZ)
        b -= lr * np.sum(dZ, axis=0, keepdims=True)
    return W, b, losses


def mlp_forward(X, W1, b1, W2, b2):
    # [BREAKPOINT 1]: Quan sát shape và giá trị kích hoạt H của lớp ẩn
    Z1 = X @ W1 + b1          # [N, H]
    H = np.tanh(Z1)           # [N, H]
    Z2 = H @ W2 + b2          # [N, 1]
    y_hat = sigmoid(Z2)       # [N, 1]
    cache = (X, Z1, H, Z2, y_hat)
    return y_hat, cache


def mlp_backward(y, cache, W2):
    # [BREAKPOINT 2]: Theo dõi từng đạo hàm ngược theo quy tắc dây chuyền (Chain Rule)
    X, Z1, H, Z2, y_hat = cache
    N = len(X)
    dZ2 = (y_hat - y) / N                 # [N, 1] — BCE + Sigmoid rút gọn thành (y_hat - y)/N
    dW2 = H.T @ dZ2                       # [H, 1]
    db2 = np.sum(dZ2, axis=0, keepdims=True)
    dH = dZ2 @ W2.T                       # [N, H]
    dZ1 = dH * (1.0 - H ** 2)             # đạo hàm của tanh(z) là 1 - tanh^2(z)
    dW1 = X.T @ dZ1                       # [2, H]
    db1 = np.sum(dZ1, axis=0, keepdims=True)
    return dW1, db1, dW2, db2


def train_mlp(X, y, hidden_dim: int = 8, lr: float = 0.5, epochs: int = 2000):
    rng = np.random.default_rng(7)
    W1 = rng.normal(0, 0.8, size=(2, hidden_dim))
    b1 = np.zeros((1, hidden_dim))
    W2 = rng.normal(0, 0.8, size=(hidden_dim, 1))
    b2 = np.zeros((1, 1))

    # Kiểm tra gradient giải tích trước khi huấn luyện
    y_hat0, cache0 = mlp_forward(X, W1, b1, W2, b2)
    dW1, db1, dW2, db2 = mlp_backward(y, cache0, W2)
    num_dW1 = numerical_gradient(lambda w: bce_loss(mlp_forward(X, w, b1, W2, b2)[0], y), W1.copy())
    num_dW2 = numerical_gradient(lambda w: bce_loss(mlp_forward(X, W1, b1, w, b2)[0], y), W2.copy())
    check_gradient("MLP W1", dW1, num_dW1)
    check_gradient("MLP W2", dW2, num_dW2)

    losses = []
    for epoch in range(epochs):
        y_hat, cache = mlp_forward(X, W1, b1, W2, b2)
        losses.append(bce_loss(y_hat, y))
        dW1, db1, dW2, db2 = mlp_backward(y, cache, W2)
        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2
        if epoch == 0:
            inspect_tensor("Layer1 H (epoch 0)", cache[2])
    return (W1, b1, W2, b2), losses


def main():
    setup_plot_style()
    print("=== LAB 01: PERCEPTRON vs MLP TRÊN BÀI TOÁN XOR ===")
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float64)
    y = np.array([[0], [1], [1], [0]], dtype=np.float64)

    W_p, b_p, loss_p = train_perceptron(X, y)
    pred_p = sigmoid(X @ W_p + b_p)
    print(f"  Perceptron 1 lớp -> loss cuối = {loss_p[-1]:.4f}, dự đoán = {np.round(pred_p.ravel(), 3)}")

    (W1, b1, W2, b2), loss_m = train_mlp(X, y)
    pred_m, _ = mlp_forward(X, W1, b1, W2, b2)
    print(f"  MLP 2 lớp        -> loss cuối = {loss_m[-1]:.4f}, dự đoán = {np.round(pred_m.ravel(), 3)}")
    assert np.all((pred_m > 0.5) == (y == 1)), "MLP phải giải đúng 100% XOR!"

    xx, yy = np.meshgrid(np.linspace(-0.4, 1.4, 160), np.linspace(-0.4, 1.4, 160))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z_p = sigmoid(grid @ W_p + b_p).reshape(xx.shape)
    Z_m = mlp_forward(grid, W1, b1, W2, b2)[0].reshape(xx.shape)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, Z, title in [
        (axes[0], Z_p, "Perceptron 1 lớp (Thất bại trên XOR)"),
        (axes[1], Z_m, "MLP 2 lớp (Giải chính xác XOR)"),
    ]:
        ax.contourf(xx, yy, Z, levels=20, cmap="RdBu_r", alpha=0.75)
        ax.contour(xx, yy, Z, levels=[0.5], colors="black", linewidths=2)
        ax.scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdBu_r", edgecolors="black", s=110, zorder=5)
        ax.set_title(title)
        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")

    axes[2].plot(loss_p, label="Perceptron (1 lớp)", linestyle="--", color="#dc2626")
    axes[2].plot(loss_m, label="MLP (2 lớp)", color="#2563eb", linewidth=2)
    axes[2].set_title("Đường cong hàm mất mát (BCE)")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Loss")
    axes[2].legend()

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab01_xor_decision_boundary.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
