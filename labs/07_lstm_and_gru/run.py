"""
Lab 07: LSTM (4 cổng + Cell State) & GRU từ đầu bằng pure NumPy + Gradient Check + Phân tích Gradient Flow.
Chạy: python3 labs/07_lstm_and_gru/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, numerical_gradient, check_gradient, output_path


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def lstm_forward(xs, h0, c0, W, b):
    """
    xs: [T, D], h0/c0: [H], W: [4H, H+D], b: [4H].
    Trả về danh sách h_t, c_t và cache để chạy backward.
    """
    T, D = xs.shape
    H = h0.shape[0]
    hs = np.zeros((T + 1, H))
    cs = np.zeros((T + 1, H))
    hs[0], cs[0] = h0, c0
    caches = []
    gates_log = {"f": [], "i": [], "o": []}

    for t in range(T):
        # [BREAKPOINT 1]: Nối [h_{t-1}, x_t] rồi nhân 1 lần với W [4H, H+D]
        z = np.concatenate([hs[t], xs[t]])  # [H + D]
        a = W @ z + b                       # [4H]
        i = sigmoid(a[0:H])                 # Input gate
        f = sigmoid(a[H:2 * H])             # Forget gate
        o = sigmoid(a[2 * H:3 * H])         # Output gate
        g = np.tanh(a[3 * H:4 * H])         # Candidate cell

        cs[t + 1] = f * cs[t] + i * g       # Băng chuyền Cell State!
        tanh_c = np.tanh(cs[t + 1])
        hs[t + 1] = o * tanh_c

        caches.append((z, i, f, o, g, cs[t], tanh_c))
        gates_log["f"].append(f)
        gates_log["i"].append(i)
        gates_log["o"].append(o)

    return hs, cs, caches, {k: np.array(v) for k, v in gates_log.items()}


def lstm_backward(dhs_out, caches, W):
    """Lan truyền ngược qua toàn bộ chuỗi LSTM, trả về dW, db và chuẩn dc_t theo thời gian."""
    T = len(caches)
    H = W.shape[0] // 4
    dW = np.zeros_like(W)
    db = np.zeros(4 * H)
    dh_next = np.zeros(H)
    dc_next = np.zeros(H)
    dc_norms = np.zeros(T)

    # [BREAKPOINT 2]: Quan sát dc_next truyền thẳng qua (dc * f)
    for t in reversed(range(T)):
        z, i, f, o, g, c_prev, tanh_c = caches[t]
        dh = dhs_out[t] + dh_next
        do = dh * tanh_c
        dc = dh * o * (1.0 - tanh_c ** 2) + dc_next
        dc_norms[t] = np.linalg.norm(dc)

        df = dc * c_prev
        di = dc * g
        dg = dc * i

        da = np.concatenate([
            di * i * (1.0 - i),
            df * f * (1.0 - f),
            do * o * (1.0 - o),
            dg * (1.0 - g ** 2),
        ])
        dW += np.outer(da, z)
        db += da
        dz = W.T @ da
        dh_next = dz[:H]
        dc_next = dc * f  # Đường cao tốc gradient của LSTM!

    return dW, db, dc_norms


def gru_forward(xs, h0, Wz, Wr, Wh):
    """GRU tối giản: chỉ có 2 cổng Update (z_t) và Reset (r_t)."""
    T = xs.shape[0]
    H = h0.shape[0]
    hs = np.zeros((T + 1, H))
    hs[0] = h0
    zs = []
    for t in range(T):
        cat = np.concatenate([hs[t], xs[t]])
        z_gate = sigmoid(Wz @ cat)
        r_gate = sigmoid(Wr @ cat)
        cat_r = np.concatenate([r_gate * hs[t], xs[t]])
        h_tilde = np.tanh(Wh @ cat_r)
        hs[t + 1] = (1.0 - z_gate) * hs[t] + z_gate * h_tilde
        zs.append(z_gate)
    return hs, np.array(zs)


def main():
    setup_plot_style()
    print("=== LAB 07: LSTM & GRU TỪ ĐẦU ===")
    rng = np.random.default_rng(42)
    T, D, H = 30, 4, 12
    xs = rng.normal(0, 0.5, size=(T, D))
    h0 = np.zeros(H)
    c0 = np.zeros(H)

    W = rng.normal(0, 0.3, size=(4 * H, H + D))
    b = np.zeros(4 * H)
    # Mẹo kinh điển (Jozefowicz et al., 2015): khởi tạo bias Forget Gate = +1.5 để nhớ lâu ngay từ đầu!
    b[H:2 * H] = 1.5

    # 1. Kiểm tra gradient giải tích của LSTM (trên 6 bước đầu)
    target = rng.normal(0, 1.0, size=H)
    def lstm_loss(W_param):
        hs, _, _, _ = lstm_forward(xs[:6], h0, c0, W_param, b)
        return float(0.5 * np.sum((hs[-1] - target) ** 2))

    hs6, _, caches6, _ = lstm_forward(xs[:6], h0, c0, W, b)
    dhs6 = np.zeros((6, H))
    dhs6[-1] = hs6[-1] - target
    dW6, _, _ = lstm_backward(dhs6, caches6, W)
    num_dW6 = numerical_gradient(lstm_loss, W.copy())
    check_gradient("LSTM W (4 gates)", dW6, num_dW6)

    # 2. So sánh gradient flow qua T=30 bước: LSTM (forget bias=+1.5) vs LSTM (bias=0) vs Vanilla RNN
    hs30, cs30, caches30, gates30 = lstm_forward(xs, h0, c0, W, b)
    dhs30 = np.zeros((T, H))
    dhs30[-1] = np.ones(H) / np.sqrt(H)
    _, _, dc_lstm_good = lstm_backward(dhs30, caches30, W)

    b_zero = np.zeros(4 * H)
    _, _, caches30_z, _ = lstm_forward(xs, h0, c0, W, b_zero)
    _, _, dc_lstm_zero = lstm_backward(dhs30, caches30_z, W)

    # Vanilla RNN đối chứng với cùng chuẩn khởi tạo
    Whh = rng.normal(0, 0.65 / np.sqrt(H), size=(H, H))
    Wxh = rng.normal(0, 0.3, size=(H, D))
    hr = [np.zeros(H)]
    for t in range(T):
        hr.append(np.tanh(Whh @ hr[-1] + Wxh @ xs[t]))
    dh = np.ones(H) / np.sqrt(H)
    rnn_norms = []
    for t in reversed(range(1, T + 1)):
        rnn_norms.append(float(np.linalg.norm(dh)))
        dh = Whh.T @ (dh * (1.0 - hr[t] ** 2))
    rnn_norms.reverse()
    rnn_norms = np.array(rnn_norms)

    # Chạy thử GRU forward để kiểm chứng shape
    Wz = rng.normal(0, 0.3, size=(H, H + D))
    Wr = rng.normal(0, 0.3, size=(H, H + D))
    Wh = rng.normal(0, 0.3, size=(H, H + D))
    hs_gru, z_gru = gru_forward(xs, h0, Wz, Wr, Wh)
    print(f"  GRU output shape = {hs_gru.shape}, mean update gate z_t = {np.mean(z_gru):.3f}")
    print(f"  Gradient tại t=1 (cách T=30): Vanilla RNN = {rnn_norms[0]:.2e} | LSTM (b_f=1.5) = {dc_lstm_good[0]:.2e}")
    assert dc_lstm_good[0] > rnn_norms[0] * 100.0

    # Vẽ hình so sánh + heatmap cổng Forget & Input
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    steps = np.arange(1, T + 1)
    axes[0].semilogy(steps, rnn_norms, "o--", color="#dc2626", label="Vanilla RNN")
    axes[0].semilogy(steps, dc_lstm_zero, "^-", color="#f59e0b", label="LSTM (bias forget = 0)")
    axes[0].semilogy(steps, dc_lstm_good, "s-", color="#2563eb", linewidth=2, label="LSTM (bias forget = +1.5)")
    axes[0].set_title("Độ lớn Gradient qua 30 bước thời gian")
    axes[0].set_xlabel("Bước thời gian t")
    axes[0].set_ylabel("Gradient Norm (log)")
    axes[0].legend(fontsize=8)

    im1 = axes[1].imshow(gates30["f"].T, aspect="auto", cmap="Blues", vmin=0, vmax=1)
    axes[1].set_title("Forget Gate $f_t$ (càng xanh càng nhớ lâu)")
    axes[1].set_xlabel("Bước thời gian t")
    axes[1].set_ylabel("Hidden unit")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(gates30["i"].T, aspect="auto", cmap="Oranges", vmin=0, vmax=1)
    axes[2].set_title("Input Gate $i_t$ (mức độ ghi mới)")
    axes[2].set_xlabel("Bước thời gian t")
    axes[2].set_ylabel("Hidden unit")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab07_lstm_gates_and_flow.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
