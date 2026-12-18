"""
Lab 02: Mini-Autograd Engine (tự viết giống PyTorch Autograd) & Backpropagation.
Chạy: python3 labs/02_autograd_and_backprop/run.py
"""
import math
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, output_path


class Value:
    """Một nút vô hướng trong đồ thị tính toán (Computation Graph)."""

    def __init__(self, data: float, _children=(), _op: str = "", label: str = ""):
        self.data = float(data)
        self.grad = 0.0
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __pow__(self, power: float):
        out = Value(self.data ** power, (self,), f"**{power}")

        def _backward():
            self.grad += (power * (self.data ** (power - 1.0))) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self):
        out = Value(self.data if self.data > 0 else 0.0, (self,), "ReLU")

        def _backward():
            self.grad += (1.0 if out.data > 0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def backward(self):
        # [BREAKPOINT 1]: Sắp xếp tô-pô đồ thị tính toán (DAG)
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()


def test_autograd_gradient():
    """Kiểm chứng đạo hàm của biểu thức phức hợp f(x, y) = tanh(x*y + x^2) - 0.5*y."""
    def expr(x_val, y_val):
        x = Value(x_val, label="x")
        y = Value(y_val, label="y")
        out = (x * y + x ** 2).tanh() - 0.5 * y
        return x, y, out

    x, y, out = expr(1.2, -0.7)
    out.backward()

    eps = 1e-6
    num_dx = (expr(1.2 + eps, -0.7)[2].data - expr(1.2 - eps, -0.7)[2].data) / (2 * eps)
    num_dy = (expr(1.2, -0.7 + eps)[2].data - expr(1.2, -0.7 - eps)[2].data) / (2 * eps)
    err_x = abs(x.grad - num_dx)
    err_y = abs(y.grad - num_dy)
    print(f"  [GRAD CHECK] df/dx: autograd={x.grad:+.6f}, numeric={num_dx:+.6f}, err={err_x:.2e}")
    print(f"  [GRAD CHECK] df/dy: autograd={y.grad:+.6f}, numeric={num_dy:+.6f}, err={err_y:.2e}")
    assert err_x < 1e-6 and err_y < 1e-6


class TinyMLP:
    """Mạng 2 -> 6 -> 1 xây hoàn toàn từ lớp Value để dễ debug từng trọng số."""

    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.W1 = [[Value(rng.normal(0, 0.8)) for _ in range(2)] for _ in range(6)]
        self.b1 = [Value(0.0) for _ in range(6)]
        self.W2 = [Value(rng.normal(0, 0.8)) for _ in range(6)]
        self.b2 = Value(0.0)

    def parameters(self):
        return [w for row in self.W1 for w in row] + self.b1 + self.W2 + [self.b2]

    def __call__(self, x):
        h = [(self.W1[i][0] * x[0] + self.W1[i][1] * x[1] + self.b1[i]).tanh() for i in range(6)]
        out = sum((self.W2[i] * h[i] for i in range(6)), self.b2)
        return out


def main():
    setup_plot_style()
    print("=== LAB 02: MINI-AUTOGRAD & BACKPROPAGATION ===")
    test_autograd_gradient()

    rng = np.random.default_rng(1)
    n_per_class = 20
    theta1 = np.linspace(0, 2 * np.pi, n_per_class, endpoint=False)
    r1 = 0.45 + rng.normal(0, 0.06, n_per_class)
    r2 = 1.15 + rng.normal(0, 0.08, n_per_class)
    X = np.vstack([
        np.c_[r1 * np.cos(theta1), r1 * np.sin(theta1)],
        np.c_[r2 * np.cos(theta1), r2 * np.sin(theta1)],
    ])
    y = np.array([1.0] * n_per_class + [-1.0] * n_per_class)

    model = TinyMLP(seed=3)
    losses = []
    grad_norms = []
    for step in range(90):
        preds = [model(xi) for xi in X]
        data_loss = sum(((p - yi) ** 2 for p, yi in zip(preds, y)), Value(0.0)) * (1.0 / len(X))
        reg_loss = sum((p * p for p in model.parameters()), Value(0.0)) * 1e-4
        loss = data_loss + reg_loss

        for p in model.parameters():
            p.grad = 0.0
        loss.backward()

        gnorm = math.sqrt(sum(p.grad ** 2 for p in model.parameters()))
        grad_norms.append(gnorm)
        losses.append(loss.data)

        lr = 0.12
        for p in model.parameters():
            p.data -= lr * p.grad

    acc = np.mean([(model(xi).data > 0) == (yi > 0) for xi, yi in zip(X, y)])
    print(f"  Sau 90 bước: loss = {losses[-1]:.4f}, accuracy = {acc*100:.1f}%")
    assert acc >= 0.90, f"Độ chính xác quá thấp: {acc}"

    xx, yy = np.meshgrid(np.linspace(-1.6, 1.6, 70), np.linspace(-1.6, 1.6, 70))
    Z = np.array([model([a, b]).data for a, b in zip(xx.ravel(), yy.ravel())]).reshape(xx.shape)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    axes[0].contourf(xx, yy, Z, levels=20, cmap="RdBu_r", alpha=0.75)
    axes[0].contour(xx, yy, Z, levels=[0.0], colors="black", linewidths=2)
    axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap="RdBu_r", edgecolors="black", s=55)
    axes[0].set_title("Ranh giới quyết định (Autograd tự viết)")

    axes[1].plot(losses, color="#2563eb", linewidth=2)
    axes[1].set_title("Hàm mất mát qua các bước")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Loss")

    axes[2].plot(grad_norms, color="#059669", linewidth=2)
    axes[2].set_title("Chuẩn Gradient")
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel("Grad Norm")

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab02_autograd_training.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
