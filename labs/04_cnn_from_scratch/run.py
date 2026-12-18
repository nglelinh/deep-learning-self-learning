"""
Lab 04: Mạng Tích Chập 2D (CNN) từ đầu bằng pure NumPy (Conv2D + ReLU + MaxPool2D + Linear).
Chạy: python3 labs/04_cnn_from_scratch/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, inspect_tensor, numerical_gradient, check_gradient, output_path


def make_shape_dataset(n_per_class: int = 40, seed: int = 42):
    """Tạo bộ ảnh 8x8 gồm 3 lớp: 0 = dấu cộng (+), 1 = chữ X, 2 = hình vuông rỗng."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n_per_class):
        # Lớp 0: Dấu cộng (+)
        img0 = np.zeros((8, 8))
        img0[3:5, 1:7] = 1.0
        img0[1:7, 3:5] = 1.0
        X.append(img0 + rng.normal(0, 0.12, (8, 8)))
        y.append(0)

        # Lớp 1: Chữ X
        img1 = np.zeros((8, 8))
        for k in range(1, 7):
            img1[k, k] = 1.0
            img1[k, 7 - k] = 1.0
        X.append(img1 + rng.normal(0, 0.12, (8, 8)))
        y.append(1)

        # Lớp 2: Hình vuông rỗng
        img2 = np.zeros((8, 8))
        img2[1, 1:7] = 1.0
        img2[6, 1:7] = 1.0
        img2[1:7, 1] = 1.0
        img2[1:7, 6] = 1.0
        X.append(img2 + rng.normal(0, 0.12, (8, 8)))
        y.append(2)

    X = np.array(X, dtype=np.float64)[:, None, :, :]  # [N, 1, 8, 8]
    y = np.array(y, dtype=np.int64)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def conv2d_forward(X, W, b):
    # X: [N, C_in, H, W], W: [C_out, C_in, kH, kW], b: [C_out]
    N, C_in, H, W_in = X.shape
    C_out, _, kH, kW = W.shape
    out_H, out_W = H - kH + 1, W_in - kW + 1
    out = np.zeros((N, C_out, out_H, out_W), dtype=np.float64)
    for i in range(out_H):
        for j in range(out_W):
            patch = X[:, :, i:i + kH, j:j + kW]  # [N, C_in, kH, kW]
            out[:, :, i, j] = np.tensordot(patch, W, axes=([1, 2, 3], [1, 2, 3])) + b
    return out, (X, W, b)


def conv2d_backward(dout, cache):
    X, W, b = cache
    N, C_in, H, W_in = X.shape
    C_out, _, kH, kW = W.shape
    _, _, out_H, out_W = dout.shape
    dX = np.zeros_like(X)
    dW = np.zeros_like(W)
    db = np.sum(dout, axis=(0, 2, 3))
    for i in range(out_H):
        for j in range(out_W):
            patch = X[:, :, i:i + kH, j:j + kW]
            # dW += sum_n dout[n, c_out, i, j] * patch[n, c_in, :, :]
            dW += np.tensordot(dout[:, :, i, j], patch, axes=([0], [0]))
            dX[:, :, i:i + kH, j:j + kW] += np.tensordot(dout[:, :, i, j], W, axes=([1], [0]))
    return dX, dW, db


def maxpool2d_forward(X, size: int = 2):
    N, C, H, W = X.shape
    out_H, out_W = H // size, W // size
    out = np.zeros((N, C, out_H, out_W), dtype=np.float64)
    for i in range(out_H):
        for j in range(out_W):
            window = X[:, :, i * size:(i + 1) * size, j * size:(j + 1) * size]
            out[:, :, i, j] = np.max(window, axis=(2, 3))
    return out, (X, size)


def maxpool2d_backward(dout, cache):
    X, size = cache
    N, C, H, W = X.shape
    out_H, out_W = dout.shape[2], dout.shape[3]
    dX = np.zeros_like(X)
    for i in range(out_H):
        for j in range(out_W):
            window = X[:, :, i * size:(i + 1) * size, j * size:(j + 1) * size]
            max_val = np.max(window, axis=(2, 3), keepdims=True)
            mask = (window == max_val)
            # Chia đều nếu hòa cực đại (hiếm gặp với float)
            mask = mask / np.sum(mask, axis=(2, 3), keepdims=True)
            dX[:, :, i * size:(i + 1) * size, j * size:(j + 1) * size] += mask * dout[:, :, i:i + 1, j:j + 1]
    return dX


def softmax_ce(logits, y):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=1, keepdims=True)
    N = len(y)
    loss = float(-np.mean(np.log(probs[np.arange(N), y] + 1e-12)))
    dlogits = probs.copy()
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    return loss, probs, dlogits


def main():
    setup_plot_style()
    print("=== LAB 04: CNN 2D TỪ ĐẦU (CONV2D + MAXPOOL2D) ===")
    X, y = make_shape_dataset(n_per_class=40, seed=42)
    X_tr, y_tr = X[:96], y[:96]
    X_te, y_te = X[96:], y[96:]

    rng = np.random.default_rng(7)
    W_conv = rng.normal(0, 0.35, size=(4, 1, 3, 3))
    b_conv = np.zeros(4)
    W_fc = rng.normal(0, 0.25, size=(4 * 3 * 3, 3))
    b_fc = np.zeros(3)

    # Kiểm tra gradient Conv2D trên 4 mẫu đầu
    def forward_loss(W_c):
        c, _ = conv2d_forward(X_tr[:4], W_c, b_conv)
        r = np.maximum(0.0, c)
        p, _ = maxpool2d_forward(r, 2)
        logits = p.reshape(4, -1) @ W_fc + b_fc
        return softmax_ce(logits, y_tr[:4])[0]

    c0, c_cache = conv2d_forward(X_tr[:4], W_conv, b_conv)
    r0 = np.maximum(0.0, c0)
    p0, p_cache = maxpool2d_forward(r0, 2)
    _, _, dlogits0 = softmax_ce(p0.reshape(4, -1) @ W_fc + b_fc, y_tr[:4])
    dp0 = (dlogits0 @ W_fc.T).reshape(p0.shape)
    dr0 = maxpool2d_backward(dp0, p_cache)
    dc0 = dr0 * (c0 > 0)
    _, dW_conv0, _ = conv2d_backward(dc0, c_cache)
    num_dW_conv = numerical_gradient(forward_loss, W_conv.copy())
    check_gradient("Conv2D W", dW_conv0, num_dW_conv)

    # Huấn luyện
    losses = []
    lr = 0.25
    for epoch in range(45):
        c, c_cache = conv2d_forward(X_tr, W_conv, b_conv)
        r = np.maximum(0.0, c)
        p, p_cache = maxpool2d_forward(r, 2)
        flat = p.reshape(len(X_tr), -1)
        logits = flat @ W_fc + b_fc
        loss, probs, dlogits = softmax_ce(logits, y_tr)
        losses.append(loss)

        if epoch == 0:
            inspect_tensor("Conv2D out", c)
            inspect_tensor("MaxPool out", p)

        dW_fc = flat.T @ dlogits
        db_fc = np.sum(dlogits, axis=0)
        dflat = dlogits @ W_fc.T
        dr = maxpool2d_backward(dflat.reshape(p.shape), p_cache)
        dc = dr * (c > 0)
        _, dW_conv, db_conv = conv2d_backward(dc, c_cache)

        W_conv -= lr * dW_conv
        b_conv -= lr * db_conv
        W_fc -= lr * dW_fc
        b_fc -= lr * db_fc

    # Đánh giá tập test
    c_te, _ = conv2d_forward(X_te, W_conv, b_conv)
    p_te, _ = maxpool2d_forward(np.maximum(0.0, c_te), 2)
    preds = np.argmax(p_te.reshape(len(X_te), -1) @ W_fc + b_fc, axis=1)
    acc = float(np.mean(preds == y_te))
    print(f"  Sau 45 epoch: loss cuối = {losses[-1]:.4f}, Test accuracy = {acc*100:.1f}%")
    assert acc >= 0.95, f"Test accuracy CNN quá thấp: {acc}"

    # Vẽ bộ lọc học được & feature map của 1 mẫu chữ X
    idx_x = int(np.where(y_te == 1)[0][0])
    sample = X_te[idx_x:idx_x + 1]
    fmap, _ = conv2d_forward(sample, W_conv, b_conv)
    fmap = np.maximum(0.0, fmap)[0]  # [4, 6, 6]

    fig, axes = plt.subplots(2, 5, figsize=(13, 5.2))
    axes[0, 0].imshow(sample[0, 0], cmap="gray")
    axes[0, 0].set_title("Ảnh đầu vào (Chữ X)")
    axes[0, 0].axis("off")
    for k in range(4):
        axes[0, k + 1].imshow(W_conv[k, 0], cmap="coolwarm")
        axes[0, k + 1].set_title(f"Filter {k+1} (3×3)")
        axes[0, k + 1].axis("off")

    axes[1, 0].plot(losses, color="#2563eb", linewidth=2)
    axes[1, 0].set_title("Train Loss")
    axes[1, 0].set_xlabel("Epoch")
    for k in range(4):
        axes[1, k + 1].imshow(fmap[k], cmap="viridis")
        axes[1, k + 1].set_title(f"Feature Map {k+1} (6×6)")
        axes[1, k + 1].axis("off")

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab04_cnn_filters_and_maps.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
