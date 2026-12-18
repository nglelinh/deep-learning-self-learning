"""
Lab 06: Vanilla RNN + BPTT từ đầu, phân tích Vanishing/Exploding Gradient & Mini Char-RNN.
Chạy: python3 labs/06_rnn_from_scratch/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, numerical_gradient, check_gradient, output_path


def rnn_forward(xs, h0, Wxh, Whh, Why, bh, by):
    """xs: [T, vocab_size] one-hot."""
    T = xs.shape[0]
    H = Whh.shape[0]
    hs = np.zeros((T + 1, H), dtype=np.float64)
    hs[0] = h0
    logits = np.zeros((T, Why.shape[0]), dtype=np.float64)
    for t in range(T):
        hs[t + 1] = np.tanh(xs[t] @ Wxh.T + hs[t] @ Whh.T + bh)
        logits[t] = hs[t + 1] @ Why.T + by
    return logits, hs


def rnn_loss_and_bptt(xs, targets, h0, Wxh, Whh, Why, bh, by):
    logits, hs = rnn_forward(xs, h0, Wxh, Whh, Why, bh, by)
    T = len(targets)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= np.sum(probs, axis=1, keepdims=True)
    loss = float(-np.mean(np.log(probs[np.arange(T), targets] + 1e-12)))

    dWxh = np.zeros_like(Wxh)
    dWhh = np.zeros_like(Whh)
    dWhy = np.zeros_like(Why)
    dbh = np.zeros_like(bh)
    dby = np.zeros_like(by)
    dh_next = np.zeros_like(h0)
    dh_norms = np.zeros(T)

    # [BREAKPOINT 1]: BPTT đi ngược từ t = T-1 về t = 0
    for t in reversed(range(T)):
        dy = probs[t].copy()
        dy[targets[t]] -= 1.0
        dy /= T
        dWhy += np.outer(dy, hs[t + 1])
        dby += dy

        dh = Why.T @ dy + dh_next
        dh_norms[t] = np.linalg.norm(dh)
        dtanh = dh * (1.0 - hs[t + 1] ** 2)
        dbh += dtanh
        dWxh += np.outer(dtanh, xs[t])
        dWhh += np.outer(dtanh, hs[t])
        dh_next = Whh.T @ dtanh

    return loss, (dWxh, dWhh, dWhy, dbh, dby), dh_norms


def measure_bptt_spectral_radius(T: int = 25, H: int = 16, scale: float = 0.6):
    """Đo độ lớn gradient d(h_T)/d(h_t) theo khoảng cách thời gian với các scale của Whh."""
    rng = np.random.default_rng(1)
    # Tạo ma trận trực giao rồi nhân với scale để kiểm soát chính xác bán kính phổ
    Q, _ = np.linalg.qr(rng.normal(size=(H, H)))
    Whh = scale * Q
    hs = [np.zeros(H)]
    for _ in range(T):
        x_in = rng.normal(0, 0.2, size=H)
        hs.append(np.tanh(Whh @ hs[-1] + x_in))

    dh = np.ones(H) / np.sqrt(H)
    norms = []
    for t in reversed(range(1, T + 1)):
        norms.append(float(np.linalg.norm(dh)))
        dh = Whh.T @ (dh * (1.0 - hs[t] ** 2))
    norms.reverse()
    return np.array(norms)


def main():
    setup_plot_style()
    print("=== LAB 06: VANILLA RNN & BPTT ===")
    text = "deep learning "
    chars = sorted(set(text))
    c2i = {c: i for i, c in enumerate(chars)}
    i2c = {i: c for c, i in c2i.items()}
    V = len(chars)
    H = 24

    seq = text * 2
    xs = np.eye(V)[[c2i[c] for c in seq[:-1]]]
    targets = np.array([c2i[c] for c in seq[1:]])

    rng = np.random.default_rng(7)
    Wxh = rng.normal(0, 0.2, size=(H, V))
    Whh = rng.normal(0, 0.2, size=(H, H))
    Why = rng.normal(0, 0.2, size=(V, H))
    bh = np.zeros(H)
    by = np.zeros(V)
    h0 = np.zeros(H)

    # Kiểm tra gradient BPTT trên Whh
    _, grads0, _ = rnn_loss_and_bptt(xs[:6], targets[:6], h0, Wxh, Whh, Why, bh, by)
    num_dWhh = numerical_gradient(
        lambda w: rnn_loss_and_bptt(xs[:6], targets[:6], h0, Wxh, w, Why, bh, by)[0],
        Whh.copy(),
    )
    check_gradient("RNN BPTT Whh", grads0[1], num_dWhh)

    # Huấn luyện Mini Char-RNN với Adagrad + Gradient Clipping
    mWxh, mWhh, mWhy, mbh, mby = [np.zeros_like(p) for p in (Wxh, Whh, Why, bh, by)]
    losses = []
    for step in range(250):
        loss, grads, _ = rnn_loss_and_bptt(xs, targets, h0, Wxh, Whh, Why, bh, by)
        losses.append(loss)
        # Gradient Clipping trong [-5, 5] để tránh bùng nổ gradient
        clipped = [np.clip(g, -5.0, 5.0) for g in grads]
        for param, g, mem in zip(
            [Wxh, Whh, Why, bh, by],
            clipped,
            [mWxh, mWhh, mWhy, mbh, mby],
        ):
            mem += g * g
            param -= 0.1 * g / (np.sqrt(mem) + 1e-8)

    # Sinh thử chuỗi từ ký tự 'd'
    h = np.zeros(H)
    cur = c2i["d"]
    gen = ["d"]
    for _ in range(len(text) - 1):
        x_vec = np.eye(V)[cur]
        h = np.tanh(Wxh @ x_vec + Whh @ h + bh)
        logits = Why @ h + by
        cur = int(np.argmax(logits))
        gen.append(i2c[cur])
    gen_str = "".join(gen)
    print(f"  Loss cuối = {losses[-1]:.4f} | Chuỗi sinh ra: '{gen_str}' (mục tiêu: '{text}')")
    assert gen_str.strip() == text.strip(), f"RNN chưa thuộc chuỗi: {gen_str}"

    # Đo Vanishing vs Exploding Gradient theo độ dài T=25
    T = 25
    g_vanish = measure_bptt_spectral_radius(T, scale=0.7)
    g_stable = measure_bptt_spectral_radius(T, scale=1.05)
    g_explode = measure_bptt_spectral_radius(T, scale=1.6)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    steps_t = np.arange(1, T + 1)
    axes[0].semilogy(steps_t, g_vanish, "o--", color="#dc2626", label="rho(Whh)=0.7 (Vanishing)")
    axes[0].semilogy(steps_t, g_stable, "s-", color="#059669", label="rho(Whh)=1.05 (Cân bằng)")
    axes[0].semilogy(steps_t, g_explode, "^-", color="#f59e0b", label="rho(Whh)=1.6 (Exploding)")
    axes[0].set_title("BPTT: Vanishing vs Exploding Gradient theo thời gian")
    axes[0].set_xlabel("Bước thời gian t (T=25 là cuối chuỗi)")
    axes[0].set_ylabel("||dh_T / dh_t||_2 (log)")
    axes[0].legend(fontsize=8)

    axes[1].plot(losses, color="#2563eb", linewidth=2)
    axes[1].set_title(f"Char-RNN Training Loss (Sinh: '{gen_str.strip()}')")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Cross-Entropy Loss")

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab06_rnn_bptt_analysis.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
