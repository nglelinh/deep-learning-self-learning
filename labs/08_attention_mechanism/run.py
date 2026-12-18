"""
Lab 08: Scaled Dot-Product Attention, Causal Masking & Multi-Head Attention từ đầu (pure NumPy).
Chạy: python3 labs/08_attention_mechanism/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, inspect_tensor, numerical_gradient, check_gradient, output_path


def softmax(x, axis=-1):
    x_shift = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x_shift)
    return e / np.sum(e, axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, causal_mask: bool = False):
    """Q, K, V: [T, d_k]. Trả về out [T, d_v], attn_weights [T, T], cache."""
    T, d_k = Q.shape
    scores = (Q @ K.T) / np.sqrt(d_k)  # [T, T]
    if causal_mask:
        # Che tương lai: mọi vị trí j > i đều gán -1e9 -> softmax ra 0
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
    attn = softmax(scores, axis=-1)    # [T, T], mỗi hàng tổng = 1
    out = attn @ V                     # [T, d_v]
    return out, attn, (Q, K, V, attn, d_k)


def attention_backward(dout, cache):
    """Đạo hàm ngược chuẩn cho Scaled Dot-Product Attention."""
    Q, K, V, attn, d_k = cache
    dV = attn.T @ dout                                     # [T, d_v]
    dattn = dout @ V.T                                     # [T, T]
    # Đạo hàm Softmax theo từng hàng: attn * (dattn - sum(dattn * attn))
    dot = np.sum(dattn * attn, axis=-1, keepdims=True)
    dscores = attn * (dattn - dot)                         # [T, T]
    scale = 1.0 / np.sqrt(d_k)
    dQ = (dscores @ K) * scale
    dK = (dscores.T @ Q) * scale
    return dQ, dK, dV


def demo_why_scale_sqrt_dk():
    """Chứng minh thực nghiệm: không chia sqrt(d_k) làm softmax bão hòa (entropy về 0)."""
    rng = np.random.default_rng(0)
    dims = [4, 16, 64, 256, 512]
    ent_unscaled, ent_scaled = [], []
    for d in dims:
        q = rng.normal(0, 1, size=(1, d))
        k = rng.normal(0, 1, size=(10, d))
        p_un = softmax(q @ k.T)[0]
        p_sc = softmax((q @ k.T) / np.sqrt(d))[0]
        ent_unscaled.append(float(-np.sum(p_un * np.log(p_un + 1e-12))))
        ent_scaled.append(float(-np.sum(p_sc * np.log(p_sc + 1e-12))))
    return dims, ent_unscaled, ent_scaled


def main():
    setup_plot_style()
    print("=== LAB 08: SCALED DOT-PRODUCT & MULTI-HEAD ATTENTION ===")
    tokens = ["Con", "mèo", "đen", "ngủ", "trên", "thảm"]
    T, d_model, n_heads = len(tokens), 16, 2
    d_head = d_model // n_heads

    rng = np.random.default_rng(10)
    X = rng.normal(0, 0.8, size=(T, d_model))
    # Tạo tương đồng ngữ nghĩa nhẹ giữa ("mèo", "đen") và ("ngủ", "thảm") để bản đồ chú ý trực quan
    X[2] = 0.7 * X[1] + 0.3 * rng.normal(0, 0.5, size=d_model)
    X[5] = 0.7 * X[3] + 0.3 * rng.normal(0, 0.5, size=d_model)

    WQ = rng.normal(0, 0.5, size=(d_model, d_model))
    WK = rng.normal(0, 0.5, size=(d_model, d_model))
    WV = rng.normal(0, 0.5, size=(d_model, d_model))

    Q, K, V = X @ WQ, X @ WK, X @ WV
    inspect_tensor("Q (= X @ WQ)", Q)

    # 1. Gradient check cho Scaled Dot-Product Attention (Causal)
    G_target = rng.normal(0, 1.0, size=(T, d_model))
    out_c, attn_c, cache_c = scaled_dot_product_attention(Q, K, V, causal_mask=True)
    dQ, dK, dV = attention_backward(G_target, cache_c)
    num_dQ = numerical_gradient(lambda q: float(np.sum(scaled_dot_product_attention(q, K, V, True)[0] * G_target)), Q.copy())
    num_dK = numerical_gradient(lambda k: float(np.sum(scaled_dot_product_attention(Q, k, V, True)[0] * G_target)), K.copy())
    check_gradient("Attention dQ", dQ, num_dQ)
    check_gradient("Attention dK", dK, num_dK)

    # 2. Bidirectional vs Causal vs Multi-Head
    _, attn_bi, _ = scaled_dot_product_attention(Q, K, V, causal_mask=False)
    head_attns = []
    for h in range(n_heads):
        sl = slice(h * d_head, (h + 1) * d_head)
        _, ah, _ = scaled_dot_product_attention(Q[:, sl], K[:, sl], V[:, sl], causal_mask=True)
        head_attns.append(ah)

    # Kiểm tra mỗi hàng tổng = 1 và tam giác trên causal = 0
    assert np.allclose(np.sum(attn_c, axis=-1), 1.0)
    assert np.allclose(np.triu(attn_c, k=1), 0.0)

    # 3. Thí nghiệm scaling 1/sqrt(d_k)
    dims, ent_un, ent_sc = demo_why_scale_sqrt_dk()
    print(f"  Entropy Softmax tại d_k=512: Không chia sqrt(d_k) = {ent_un[-1]:.3f} (bão hòa!) | Có chia = {ent_sc[-1]:.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    im0 = axes[0].imshow(attn_bi, cmap="Blues", vmin=0, vmax=0.7)
    axes[0].set_xticks(range(T)); axes[0].set_xticklabels(tokens, rotation=30)
    axes[0].set_yticks(range(T)); axes[0].set_yticklabels(tokens)
    axes[0].set_title("Bidirectional Attention (kiểu BERT)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(attn_c, cmap="Purples", vmin=0, vmax=0.7)
    axes[1].set_xticks(range(T)); axes[1].set_xticklabels(tokens, rotation=30)
    axes[1].set_yticks(range(T)); axes[1].set_yticklabels(tokens)
    axes[1].set_title("Causal Masked Attention (kiểu GPT)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    axes[2].plot(dims, ent_un, "o--", color="#dc2626", label="Không chia sqrt(d_k) (bão hòa)")
    axes[2].plot(dims, ent_sc, "s-", color="#2563eb", linewidth=2, label="Chia cho sqrt(d_k) (ổn định)")
    axes[2].set_xscale("log", base=2)
    axes[2].set_title("Vì sao phải chia $\\sqrt{d_k}$ trong Attention?")
    axes[2].set_xlabel("Chiều d_k (log2)")
    axes[2].set_ylabel("Entropy của Softmax")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab08_attention_heatmaps.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
