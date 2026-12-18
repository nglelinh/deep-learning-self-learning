"""
Lab 09: Mini-GPT (Decoder-only Transformer) hoàn chỉnh từ đầu bằng pure NumPy.
Huấn luyện Next-Token Prediction và sinh chuỗi tự hồi quy (Autoregressive).
Chạy: python3 labs/09_mini_transformer_gpt/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, inspect_tensor, output_path


def softmax(x, axis=-1):
    xs = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(xs)
    return e / np.sum(e, axis=axis, keepdims=True)


def layernorm_fwd(x, eps=1e-5):
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    xh = (x - mu) / np.sqrt(var + eps)
    return xh, (x, var, xh, eps)


def layernorm_bwd(dout, cache):
    x, var, xh, eps = cache
    D = x.shape[-1]
    inv = 1.0 / np.sqrt(var + eps)
    return (1.0 / D) * inv * (
        D * dout
        - np.sum(dout, axis=-1, keepdims=True)
        - xh * np.sum(dout * xh, axis=-1, keepdims=True)
    )


def sinusoidal_pe(max_len: int, d_model: int) -> np.ndarray:
    pe = np.zeros((max_len, d_model))
    pos = np.arange(max_len)[:, None]
    div = np.exp(np.arange(0, d_model, 2) * (-np.log(10000.0) / d_model))
    pe[:, 0::2] = np.sin(pos * div)
    pe[:, 1::2] = np.cos(pos * div)
    return pe


class MiniGPT:
    """1-layer Pre-LN Decoder-only Transformer với đầy đủ forward & backward."""

    def __init__(self, vocab_size: int, d_model: int = 24, d_ff: int = 48, max_len: int = 16, seed: int = 42):
        rng = np.random.default_rng(seed)
        s = 0.25
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pe = sinusoidal_pe(max_len, d_model)
        self.params = {
            "W_emb": rng.normal(0, s, (vocab_size, d_model)),
            "W_Q": rng.normal(0, s, (d_model, d_model)),
            "W_K": rng.normal(0, s, (d_model, d_model)),
            "W_V": rng.normal(0, s, (d_model, d_model)),
            "W_O": rng.normal(0, s, (d_model, d_model)),
            "W_1": rng.normal(0, s, (d_model, d_ff)),
            "b_1": np.zeros(d_ff),
            "W_2": rng.normal(0, s, (d_ff, d_model)),
            "b_2": np.zeros(d_model),
            "W_lm": rng.normal(0, s, (d_model, vocab_size)),
            "b_lm": np.zeros(vocab_size),
        }
        # Trạng thái Adam cho từng tham số
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t_step = 0

    def forward(self, token_ids):
        T = len(token_ids)
        p = self.params
        x0 = p["W_emb"][token_ids] + self.pe[:T]            # [T, D]

        # Block 1: Pre-LN + Causal Self-Attention + Residual
        ln1, ln1_c = layernorm_fwd(x0)
        Q, K, V = ln1 @ p["W_Q"], ln1 @ p["W_K"], ln1 @ p["W_V"]
        scores = (Q @ K.T) / np.sqrt(self.d_model)
        mask = np.triu(np.ones((T, T), dtype=bool), k=1)
        scores = np.where(mask, -1e9, scores)
        attn = softmax(scores, axis=-1)                     # [T, T]
        ctx = attn @ V                                      # [T, D]
        x1 = x0 + ctx @ p["W_O"]                            # Residual 1

        # Block 2: Pre-LN + FFN (ReLU) + Residual
        ln2, ln2_c = layernorm_fwd(x1)
        h_pre = ln2 @ p["W_1"] + p["b_1"]                   # [T, d_ff]
        h = np.maximum(0.0, h_pre)
        x2 = x1 + h @ p["W_2"] + p["b_2"]                   # Residual 2

        # Final LN + LM Head
        lnf, lnf_c = layernorm_fwd(x2)
        logits = lnf @ p["W_lm"] + p["b_lm"]                # [T, V]
        cache = (token_ids, x0, ln1, ln1_c, Q, K, V, attn, ctx, x1, ln2, ln2_c, h_pre, h, x2, lnf, lnf_c)
        return logits, attn, cache

    def backward_and_step(self, logits, targets, cache, lr: float = 0.02):
        (token_ids, x0, ln1, ln1_c, Q, K, V, attn, ctx, x1, ln2, ln2_c, h_pre, h, x2, lnf, lnf_c) = cache
        T = len(targets)
        probs = softmax(logits, axis=-1)
        loss = float(-np.mean(np.log(probs[np.arange(T), targets] + 1e-12)))

        dlogits = probs.copy()
        dlogits[np.arange(T), targets] -= 1.0
        dlogits /= T

        p = self.params
        grads = {k: np.zeros_like(v) for k, v in p.items()}

        grads["W_lm"] = lnf.T @ dlogits
        grads["b_lm"] = np.sum(dlogits, axis=0)
        dlnf = dlogits @ p["W_lm"].T
        dx2 = layernorm_bwd(dlnf, lnf_c)

        # Backward Block 2 (FFN + Residual)
        grads["W_2"] = h.T @ dx2
        grads["b_2"] = np.sum(dx2, axis=0)
        dh = (dx2 @ p["W_2"].T) * (h_pre > 0)
        grads["W_1"] = ln2.T @ dh
        grads["b_1"] = np.sum(dh, axis=0)
        dln2 = dh @ p["W_1"].T
        dx1 = dx2 + layernorm_bwd(dln2, ln2_c)

        # Backward Block 1 (Causal Self-Attention + Residual)
        grads["W_O"] = ctx.T @ dx1
        dctx = dx1 @ p["W_O"].T
        dV = attn.T @ dctx
        dattn = dctx @ V.T
        dscores = attn * (dattn - np.sum(dattn * attn, axis=-1, keepdims=True))
        sc = 1.0 / np.sqrt(self.d_model)
        dQ = (dscores @ K) * sc
        dK = (dscores.T @ Q) * sc

        grads["W_Q"] = ln1.T @ dQ
        grads["W_K"] = ln1.T @ dK
        grads["W_V"] = ln1.T @ dV
        dln1 = dQ @ p["W_Q"].T + dK @ p["W_K"].T + dV @ p["W_V"].T
        dx0 = dx1 + layernorm_bwd(dln1, ln1_c)

        np.add.at(grads["W_emb"], token_ids, dx0)

        # Cập nhật Adam
        self.t_step += 1
        for k in p:
            g = np.clip(grads[k], -5.0, 5.0)
            self.m[k] = 0.9 * self.m[k] + 0.1 * g
            self.v[k] = 0.999 * self.v[k] + 0.001 * (g * g)
            mh = self.m[k] / (1.0 - 0.9 ** self.t_step)
            vh = self.v[k] / (1.0 - 0.999 ** self.t_step)
            p[k] -= lr * mh / (np.sqrt(vh) + 1e-8)

        return loss

    def generate(self, prompt_ids, max_new_tokens: int = 8):
        seq = list(prompt_ids)
        for _ in range(max_new_tokens):
            logits, _, _ = self.forward(np.array(seq))
            next_id = int(np.argmax(logits[-1]))
            seq.append(next_id)
        return seq


def main():
    setup_plot_style()
    print("=== LAB 09: MINI-GPT (DECODER-ONLY TRANSFORMER) ===")
    vocab = ["<BOS>", "A", "B", "C", "D", "<EOS>"]
    t2i = {t: i for i, t in enumerate(vocab)}
    i2t = {i: t for t, i in t2i.items()}

    # Chuỗi huấn luyện: <BOS> A B C D A B C D <EOS>
    tokens = ["<BOS>", "A", "B", "C", "D", "A", "B", "C", "D", "<EOS>"]
    ids = np.array([t2i[t] for t in tokens])
    inp_ids, tgt_ids = ids[:-1], ids[1:]

    model = MiniGPT(vocab_size=len(vocab), d_model=24, d_ff=48, max_len=16, seed=42)
    losses = []
    for step in range(220):
        logits, attn, cache = model.forward(inp_ids)
        if step == 0:
            inspect_tensor("MiniGPT Logits", logits)
        loss = model.backward_and_step(logits, tgt_ids, cache, lr=0.015)
        losses.append(loss)

    gen_ids = model.generate([t2i["<BOS>"]], max_new_tokens=9)
    gen_tokens = [i2t[i] for i in gen_ids]
    print(f"  Loss cuối = {losses[-1]:.4f}")
    print(f"  Prompt '<BOS>' -> Mini-GPT sinh: {' '.join(gen_tokens)}")
    assert gen_tokens == tokens, f"Mini-GPT sinh chưa khớp: {gen_tokens}"

    # Vẽ Loss & Ma trận Causal Attention sau huấn luyện
    logits_f, attn_f, _ = model.forward(inp_ids)
    probs_f = softmax(logits_f, axis=-1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    axes[0].plot(losses, color="#2563eb", linewidth=2)
    axes[0].set_title("Mini-GPT Training Loss (Next-Token CE)")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")

    im1 = axes[1].imshow(attn_f, cmap="viridis", vmin=0, vmax=1)
    lbls = tokens[:-1]
    axes[1].set_xticks(range(len(lbls))); axes[1].set_xticklabels(lbls, rotation=35, fontsize=8)
    axes[1].set_yticks(range(len(lbls))); axes[1].set_yticklabels(lbls, fontsize=8)
    axes[1].set_title("Causal Attention Map (sau huấn luyện)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(probs_f, cmap="Blues", vmin=0, vmax=1)
    axes[2].set_xticks(range(len(vocab))); axes[2].set_xticklabels(vocab, rotation=35, fontsize=8)
    axes[2].set_yticks(range(len(lbls))); axes[2].set_yticklabels([f"sau {t}" for t in lbls], fontsize=8)
    axes[2].set_title("Xác suất dự đoán Token kế tiếp")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab09_mini_gpt_training.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
