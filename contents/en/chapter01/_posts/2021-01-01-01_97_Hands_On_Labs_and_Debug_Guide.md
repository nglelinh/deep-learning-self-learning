---
layout: post
title: "01-97 Hands-On Practice & Debugging Labs (12 Architectures)"
chapter: '01'
order: 10
owner: Deep Learning Course
lang: en
categories:
- chapter01
---

Reading equations tells you *what* a neural network computes, but **stepping through live code with a debugger—inspecting every tensor shape, activation distribution, and gradient norm—is what builds true architectural intuition**. When you watch gradients vanish in a 20-layer plain network and suddenly come alive after adding a single skip connection, the concept clicks permanently.

The **12 hands-on labs** in the [`labs/`](https://github.com/nglelinh/deep-learning-self-learning/tree/main/labs) directory are implemented purely in **Python + NumPy + Matplotlib** (no GPU or PyTorch installation required). Every forward pass, backward pass, and numerical gradient check is transparent and ready for breakpoints.

<figure style="text-align: center; margin: 1.5rem 0;">
  <img src="{{ site.baseurl }}/img/labs/dl_architecture_roadmap.svg" alt="Roadmap of 12 Hands-On Deep Learning Architecture Labs" style="max-width: 100%; height: auto; border-radius: 10px; border: 1px solid #e2e8f0;" />
  <figcaption style="margin-top: 0.5rem; font-size: 0.92rem; color: #475569;"><em>Roadmap of the 12 hands-on labs: from Perceptron and Autograd to CNNs, ResNets, RNN/LSTM, Transformer/GPT, VAE, GAN, GNN, and Diffusion.</em></figcaption>
</figure>

## Quick Start (2 Minutes)

```bash
git clone https://github.com/nglelinh/deep-learning-self-learning.git
cd deep-learning-self-learning
pip install -r labs/requirements.txt

# Run the full 12-lab verification suite (~18 seconds)
python3 labs/run_all.py

# Launch interactive Jupyter Notebooks (equations, step-by-step cells & inline plots)
jupyter lab labs/01_perceptron_and_mlp/lab.ipynb

# Or run/debug the standalone .py script in VS Code
python3 labs/01_perceptron_and_mlp/run.py
```

Each `labs/XX_*/` folder contains four self-contained pieces:
- `README.md`: intuitive walkthrough, tensor-shape diagram, **recommended breakpoint locations**, and controlled mini-experiments.
- `lab.ipynb`: interactive Jupyter Notebook organized into digestible cells with pre-rendered outputs and inline plots.
- `run.py`: standalone NumPy implementation with numerical gradient checks (`assert rel_err < 1e-6`) and automatic Matplotlib visualizations.
- `outputs/*.png`: diagnostic figures (XOR decision boundaries, gradient flow across depth/time, CNN feature maps, attention heatmaps, generative distributions).

## Complete 12-Lab Curriculum

| Lab | Directory | Related Chapters | Core Concepts & Architecture | Diagnostic Plot |
| :--- | :--- | :--- | :--- | :--- |
| **01** | `01_perceptron_and_mlp` | Ch. 02 | Linear Perceptron vs 2-layer MLP on XOR | XOR decision boundary & loss curve |
| **02** | `02_autograd_and_backprop` | Ch. 03 | Custom scalar Mini-Autograd (DAG + topological sort) | Concentric-circles convergence |
| **03** | `03_optimizers_and_regularization` | Ch. 09–10 | SGD, Momentum, RMSProp, Adam; L2 & Inverted Dropout | Ravine trajectories & overfitting gap |
| **04** | `04_cnn_from_scratch` | Ch. 04 | Conv2D, ReLU, MaxPool2D & filter backprop | Learned filters & 8$$\times$$8 feature maps |
| **05** | `05_resnet_and_batchnorm` | Ch. 04, 09 | 20-layer Plain vs ResNet vs Pre-LN ResNet | Gradient magnitude across 20 layers |
| **06** | `06_rnn_from_scratch` | Ch. 05 | Vanilla RNN, BPTT, Gradient Clipping, Char-RNN | Temporal gradient decay & text generation |
| **07** | `07_lstm_and_gru` | Ch. 06 | 4-gate LSTM + Cell State highway $$c_t$$ & GRU | Gradient flow at $$T=30$$ & gate activations |
| **08** | `08_attention_mechanism` | Ch. 07 | Scaled Dot-Product, Causal Mask, Multi-Head Attention | Attention heatmaps & $$\sqrt{d_k}$$ entropy |
| **09** | `09_mini_transformer_gpt` | Ch. 08 | Mini-GPT (Pre-LN Decoder-only Transformer) + autoregressive decoding | Training loss & per-head attention |
| **10** | `10_autoencoder_and_vae` | Ch. 12–13 | Autoencoder vs VAE (Reparameterization Trick + KL) | 2D latent space & generated samples |
| **11** | `11_gan_from_scratch` | Ch. 14 | Minimax Generator vs Discriminator on $$y = x^2$$ | Real vs fake manifold & $$D(x)$$ surface |
| **12** | `12_gnn_and_diffusion_intro` | Ch. 22 & GenAI | 2-layer GCN Message Passing & 2D Mini-DDPM | Graph node classification & reverse denoising |

## Suggested Weekend Schedule

- **Saturday — Foundations, Vision & Sequences (Labs 01–06):** Master backprop through linear layers, convolutions, residual skip connections, and BPTT.
- **Sunday — Modern Architectures & Generative Models (Labs 07–12):** Progress from LSTM and Attention to an autoregressive Mini-GPT, then explore VAE, GAN, Diffusion, and Graph Neural Networks.

## 4-Step VS Code Debugging Workflow

1. Open `run.py` alongside the lab's `README.md` and locate the recommended breakpoint lines.
2. Place breakpoints right after `forward(...)` and `backward(...)` (or on `inspect_tensor(...)` calls).
3. Press `F5` (Debug Python File) and inspect **tensor shapes**, **value statistics (`min`/`max`/`mean`/`std`)**, and **gradient norms**.
4. Run at least one **controlled ablation** (e.g., remove $$\frac{1}{\sqrt{d_k}}$$ scaling in Lab 08, remove skip connections in Lab 05, or disable gradient clipping in Lab 06) and compare the resulting plots.
