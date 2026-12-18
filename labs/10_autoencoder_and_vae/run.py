"""
Lab 10: Autoencoder vs Variational Autoencoder (VAE) bằng pure NumPy (Reparameterization Trick + KL Divergence).
Chạy: python3 labs/10_autoencoder_and_vae/run.py
"""
import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from common.debug_utils import setup_plot_style, output_path


def make_clustered_6d(n_per_cluster: int = 40, seed: int = 42):
    """Tạo 3 cụm dữ liệu trong không gian 6 chiều (để nén xuống không gian ẩn 2 chiều)."""
    rng = np.random.default_rng(seed)
    centers = np.array([
        [ 2.0,  2.0,  0.0, -1.5,  1.0,  0.5],
        [-2.0,  1.5,  2.0,  1.0, -1.5,  0.0],
        [ 0.5, -2.5, -1.5,  2.0,  0.5, -2.0],
    ])
    X, y = [], []
    for k, c in enumerate(centers):
        X.append(c + rng.normal(0, 0.35, size=(n_per_cluster, 6)))
        y.append(np.full(n_per_cluster, k))
    return np.vstack(X), np.concatenate(y)


def train_ae(X, latent_dim=2, hidden=16, epochs=400, lr=0.05):
    rng = np.random.default_rng(1)
    D = X.shape[1]
    We1 = rng.normal(0, 0.3, (D, hidden)); be1 = np.zeros(hidden)
    We2 = rng.normal(0, 0.3, (hidden, latent_dim)); be2 = np.zeros(latent_dim)
    Wd1 = rng.normal(0, 0.3, (latent_dim, hidden)); bd1 = np.zeros(hidden)
    Wd2 = rng.normal(0, 0.3, (hidden, D)); bd2 = np.zeros(D)
    losses = []
    N = len(X)
    for _ in range(epochs):
        he = np.tanh(X @ We1 + be1)
        z = he @ We2 + be2
        hd = np.tanh(z @ Wd1 + bd1)
        x_hat = hd @ Wd2 + bd2
        loss = float(np.mean((x_hat - X) ** 2))
        losses.append(loss)

        dx_hat = 2.0 * (x_hat - X) / (N * D)
        dWd2 = hd.T @ dx_hat; dbd2 = np.sum(dx_hat, axis=0)
        dhd = (dx_hat @ Wd2.T) * (1.0 - hd ** 2)
        dWd1 = z.T @ dhd; dbd1 = np.sum(dhd, axis=0)
        dz = dhd @ Wd1.T
        dWe2 = he.T @ dz; dbe2 = np.sum(dz, axis=0)
        dhe = (dz @ We2.T) * (1.0 - he ** 2)
        dWe1 = X.T @ dhe; dbe1 = np.sum(dhe, axis=0)

        for p, g in [(We1, dWe1), (be1, dbe1), (We2, dWe2), (be2, dbe2),
                     (Wd1, dWd1), (bd1, dbd1), (Wd2, dWd2), (bd2, dbd2)]:
            p -= lr * g
    he = np.tanh(X @ We1 + be1)
    z = he @ We2 + be2
    return z, losses


def train_vae(X, latent_dim=2, hidden=16, epochs=500, lr=0.04, beta=0.08):
    rng = np.random.default_rng(2)
    D = X.shape[1]
    We1 = rng.normal(0, 0.3, (D, hidden)); be1 = np.zeros(hidden)
    Wmu = rng.normal(0, 0.3, (hidden, latent_dim)); bmu = np.zeros(latent_dim)
    Wlv = rng.normal(0, 0.1, (hidden, latent_dim)); blv = np.zeros(latent_dim)
    Wd1 = rng.normal(0, 0.3, (latent_dim, hidden)); bd1 = np.zeros(hidden)
    Wd2 = rng.normal(0, 0.3, (hidden, D)); bd2 = np.zeros(D)
    rec_hist, kl_hist = [], []
    N = len(X)

    for _ in range(epochs):
        he = np.tanh(X @ We1 + be1)
        mu = he @ Wmu + bmu
        logvar = np.clip(he @ Wlv + blv, -4.0, 4.0)
        std = np.exp(0.5 * logvar)

        # [BREAKPOINT 1]: Reparameterization Trick z = mu + std * eps
        eps = rng.normal(0, 1.0, size=mu.shape)
        z = mu + std * eps

        hd = np.tanh(z @ Wd1 + bd1)
        x_hat = hd @ Wd2 + bd2

        rec_loss = float(np.mean((x_hat - X) ** 2))
        kl_loss = float(-0.5 * np.mean(np.sum(1.0 + logvar - mu ** 2 - np.exp(logvar), axis=1)))
        rec_hist.append(rec_loss)
        kl_hist.append(kl_loss)

        # Backward Reconstruction
        dx_hat = 2.0 * (x_hat - X) / (N * D)
        dWd2 = hd.T @ dx_hat; dbd2 = np.sum(dx_hat, axis=0)
        dhd = (dx_hat @ Wd2.T) * (1.0 - hd ** 2)
        dWd1 = z.T @ dhd; dbd1 = np.sum(dhd, axis=0)
        dz = dhd @ Wd1.T

        # Backward qua Reparameterization + KL Divergence
        dmu = dz + beta * (mu / N)
        dlogvar = dz * (0.5 * std * eps) + beta * (0.5 * (np.exp(logvar) - 1.0) / N)

        dWmu = he.T @ dmu; dbmu = np.sum(dmu, axis=0)
        dWlv = he.T @ dlogvar; dblv = np.sum(dlogvar, axis=0)
        dhe = (dmu @ Wmu.T + dlogvar @ Wlv.T) * (1.0 - he ** 2)
        dWe1 = X.T @ dhe; dbe1 = np.sum(dhe, axis=0)

        for p, g in [(We1, dWe1), (be1, dbe1), (Wmu, dWmu), (bmu, dbmu),
                     (Wlv, dWlv), (blv, dblv), (Wd1, dWd1), (bd1, dbd1), (Wd2, dWd2), (bd2, dbd2)]:
            p -= lr * np.clip(g, -3.0, 3.0)

    he = np.tanh(X @ We1 + be1)
    mu_final = he @ Wmu + bmu
    return mu_final, rec_hist, kl_hist


def main():
    setup_plot_style()
    print("=== LAB 10: AUTOENCODER vs VARIATIONAL AUTOENCODER (VAE) ===")
    X, y = make_clustered_6d()
    z_ae, ae_losses = train_ae(X)
    z_vae, vae_rec, vae_kl = train_vae(X)

    print(f"  AE  -> Reconstruction MSE = {ae_losses[-1]:.4f} | Latent std = {np.std(z_ae):.2f}")
    print(f"  VAE -> Reconstruction MSE = {vae_rec[-1]:.4f} | KL = {vae_kl[-1]:.4f} | Latent std = {np.std(z_vae):.2f}")
    assert ae_losses[-1] < 0.35 and vae_rec[-1] < 0.45

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1))
    cmap = ["#2563eb", "#dc2626", "#059669"]
    for k in range(3):
        axes[0].scatter(z_ae[y == k, 0], z_ae[y == k, 1], color=cmap[k], alpha=0.8, s=28, label=f"Cụm {k}")
        axes[1].scatter(z_vae[y == k, 0], z_vae[y == k, 1], color=cmap[k], alpha=0.8, s=28, label=f"Cụm {k}")
    axes[0].set_title("Không gian ẩn 2D — Autoencoder (AE)")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Không gian ẩn 2D — VAE (kéo về N(0, I))")
    axes[1].legend(fontsize=8)

    axes[2].plot(ae_losses, "--", color="#64748b", label="AE Recon MSE")
    axes[2].plot(vae_rec, color="#2563eb", linewidth=2, label="VAE Recon MSE")
    axes[2].plot(vae_kl, color="#f59e0b", linewidth=1.8, label="VAE KL Divergence")
    axes[2].set_title("Đường cong huấn luyện AE & VAE")
    axes[2].set_xlabel("Epoch")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    save_file = output_path(os.path.dirname(__file__), "lab10_ae_vs_vae.png")
    plt.savefig(save_file)
    plt.close()
    print(f"  Đã lưu hình minh họa: {save_file}")


if __name__ == "__main__":
    main()
