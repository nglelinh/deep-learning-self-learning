---
layout: post
title: 25-03 Theories of Deep Learning (Oxford C6.5 Synthesis)
chapter: '25'
order: 4
owner: "Deep Learning Course"
lang: en
categories:
  - chapter25
---

Most practical courses teach *how* to build and train neural networks, leaving the deepest questions unanswered: **why** do very deep networks approximate functions without collapsing gradients, **why** does non-convex optimization find well-behaved minima, and **what** do hidden layers actually learn? This lesson distills the sharpest mathematical results from **C6.5 Theories of Deep Learning** (Prof. Jared Tanner, Mathematical Institute, University of Oxford, 2026–27 edition).

<div class="content-box info-box textbook-block" markdown="1">

**Open-access course hub (guest access — no SSO required for slides & sheets):**
- Course page: [Oxford Mathematical Institute — C6.5 Theories of Deep Learning (2026–27)](https://courses.maths.ox.ac.uk/course/section.php?id=13591)
- Includes: **16 lecture slide decks**, **Problem Sheets 1–4** (with solutions; Sheet 4 includes diffusion code), and **3 example mini-projects** (data augmentation, optimisation, and robustness). Panopto lecture videos require Oxford SSO.

</div>

## 1. Function Representation & Exponential Expressivity with Depth (Lecture 3, Sheet 1)

The universal approximation theorems of Cybenko (1989) and Hornik (1990) show that wide two-layer networks are dense in continuous functions on compact domains, yet they do not explain the benefit of **depth**. Results by Telgarsky (2015), Yarotsky (2016), and Poggio et al. (2017) show that layer composition produces complexity growing **exponentially** with depth.

### 1.1. Telgarsky's Sawtooth Function and Yarotsky's Squaring Construction

Consider the two-layer ReLU sawtooth block with $$\phi(x) = \max(x, 0)$$:

$$
f(x) = \phi\bigl(2\phi(x) - 4\phi(x - \tfrac{1}{2})\bigr), \qquad x \in [0, 1].
$$

Iterating $$f$$ with itself $$m$$ times yields a $$2m$$-layer network $$f_m(x) = f^{\circ m}(x)$$ using only $$6m$$ weights while oscillating piecewise linearly between $$0$$ and $$1$$ at $$2^m + 1$$ equispaced breakpoints $$x_i = i \cdot 2^{-m}$$.

The piecewise-linear interpolant $$h_m(x)$$ of $$h(x) = x^2$$ on $$[0, 1]$$ at $$2^m + 1$$ uniform knots admits the exact expansion:

$$
h_m(x) = x - \sum_{s=1}^{m} 2^{-2s} f_s(x), \qquad \max_{x \in [0, 1]} \lvert x^2 - h_m(x) \rvert = 2^{-2(m+1)}.
$$

Consequently (Yarotsky 2016), approximating $$x^2$$ on $$[0, 1]$$ to uniform error $$\varepsilon > 0$$ requires only $$\mathcal{O}(\log(1/\varepsilon))$$ depth and $$\mathcal{O}(\log(1/\varepsilon))$$ weights.

### 1.2. Sobolev Spaces, the Curse of Dimensionality, and Compositional Structure

For the unit ball in the Sobolev space $$F_{n,d} = \{ f \in W^{n,\infty}([0, 1]^d) : \lVert f \rVert_{W^{n,\infty}} \le 1 \}$$, Yarotsky (2016) proved that a ReLU network of depth $$\mathcal{O}(1 + \ln(1/\varepsilon))$$ approximates any $$f \in F_{n,d}$$ to error $$\varepsilon$$ using $$\mathcal{O}(\varepsilon^{-d/n}(1 + \log(1/\varepsilon)))$$ weights—still suffering from the **curse of dimensionality** when $$d$$ is large and $$n$$ is small.

To escape this curse, Poggio et al. (2017) study **binary-tree compositional functions** $$W_{n,2}^m$$ whose constituent maps $$\mathbb{R}^2 \to \mathbb{R}$$ lie in $$C^m([0, 1]^2)$$:

| Function Class / Architecture | Weights Required for Error $$\varepsilon$$ | Takeaway |
| :--- | :--- | :--- |
| General smooth functions $$F_{m,d}$$ (Yarotsky 2016) | $$\mathcal{O}(\varepsilon^{-d/m})$$ | Exponential in input dimension $$d$$ |
| Binary-tree compositional $$W_{n,2}^m$$ (deep NN) | $$\mathcal{O}((n-1)\varepsilon^{-2/m})$$ | Effective dimension drops to $$d_{\text{eff}} = 2$$ |
| Shallow 2-layer NN on $$W_n^m$$ | $$\mathcal{O}(\varepsilon^{-d/m})$$ | Cannot exploit hierarchical structure |

Geometrically, an $$L$$-layer ReLU network with input dimension $$n_0$$ and hidden widths $$n_1, \dots, n_L$$ partitions the input space into at least (Pascanu et al. 2014):

$$
\prod_{\ell=0}^{L} n_\ell^{\min\{n_0,\, n_\ell / 2\}},
$$

linear regions, directly demonstrating exponential growth in expressivity with depth $$L$$.

---

## 2. Signal Propagation, Edge of Chaos & Attention Rank-Collapse (Lectures 5–6, Sheet 2)

### 2.1. Mean-Field Variance and Correlation Recursions (Poole et al. 2016)

For a random feedforward network $$h^{(\ell)} = W^{(\ell)}\phi(h^{(\ell-1)}) + b^{(\ell)}$$ with $$W_{ij}^{(\ell)} \sim \mathcal{N}(0, \sigma_w^2 / n_{\ell-1})$$ and $$b_i^{(\ell)} \sim \mathcal{N}(0, \sigma_b^2)$$, in the large-width limit the pre-activation variance $$q^{(\ell)} = n_\ell^{-1} \lVert h^{(\ell)} \rVert_2^2$$ follows the mean-field recursion:

$$
q^{(\ell)} = V\bigl(q^{(\ell-1)} \mid \sigma_w, \sigma_b, \phi\bigr) := \sigma_b^2 + \sigma_w^2 \int_{-\infty}^{\infty} \phi\bigl(\sqrt{q^{(\ell-1)}} z\bigr)^2 \, Dz,
$$

where $$Dz = (2\pi)^{-1/2} e^{-z^2/2}\, dz$$ is the standard Gaussian measure. Around a finite fixed point $$q^* = V(q^*)$$, the correlation $$\rho^{(\ell)} = q_{12}^{(\ell)} / q^*$$ between two inputs has slope at $$\rho = 1$$ given by:

$$
\chi_1 := \left. \frac{\partial \rho^{(\ell)}}{\partial \rho^{(\ell-1)}} \right\rvert_{\rho=1} = \sigma_w^2 \int_{-\infty}^{\infty} \bigl[\phi'(\sqrt{q^*} z)\bigr]^2 \, Dz.
$$

- **Ordered phase ($$\chi_1 < 1$$):** $$\rho = 1$$ is locally stable; distinct inputs converge to the same representation with depth, accompanied by vanishing gradients.
- **Chaotic phase ($$\chi_1 > 1$$):** $$\rho = 1$$ is unstable; nearby inputs separate exponentially and gradients explode.
- **Edge of Chaos ($$\chi_1 = 1$$):** Both forward signals and backward gradients propagate stably through very deep networks (Pennington et al. 2018). In the infinite-width limit, $$\chi_1 = \lim_{N \to \infty} N^{-1} \mathbb{E}\bigl[\operatorname{Tr}\bigl((D^{(\ell)} W^{(\ell)})^\top (D^{(\ell)} W^{(\ell)})\bigr)\bigr]$$ equals the average squared singular value of each layer's Jacobian factor.

Using the free-probability **S-transform**, Pennington et al. (2018) analyze the full spectrum of the Jacobian product $$J = \prod_{\ell=0}^{L-1} D^{(\ell)} W^{(\ell)}$$. To tighten spectral variance toward *dynamical isometry*, Murray et al. (2021) introduce **scaled-bounded** odd activations that are linear on $$[-a, a]$$ and bounded (such as *Shtanh*).

### 2.2. Rank-Collapse in Softmax Attention Layers

A softmax attention matrix is a **random Markov matrix**. As analyzed by Nait Saada et al. (2024) and Dong et al. (2021), it always exhibits an **outlying eigenvalue at $$1$$**, while the remaining spectrum concentrates inside a disk of radius $$\sim n^{-1/2}$$. Consequently, stacking $$L$$ pure self-attention layers drives representations toward a rank-1 subspace along $$\mathbf{1}_T$$ at the exponential rate $$n^{-L/2}$$, causing excessive smoothing and slow initial training analogous to $$\chi_1 < 1$$.

Three mitigation strategies highlighted in Lecture 6:
1. **Centering** (Ali et al. 2023): subtract the constant matrix $$T^{-1}\mathbf{1}_T \mathbf{1}_T^\top$$ aligned with the outlier eigenvalue.
2. **Differential Transformers** (Ye et al. 2024): subtract two attention matrices with separate $$(Q, K)$$ projections (cancelling the outlier at the cost of doubling $$Q, K$$ parameters).
3. **Mind the Gap** (Nait Saada et al. 2024): project out $$\mathbf{1}_T$$ from the columns of the value matrix $$V$$—mathematically equivalent to centering and more computationally efficient.

---

## 3. Optimization & Loss-Landscape Geometry (Lectures 7–10, Sheet 3)

### 3.1. SGD Convergence and Non-Equivalence of Weight Decay for Adaptive Optimizers

Let $$L \in C^1(\mathbb{R}^n)$$ be bounded below by $$L_{\text{low}}$$ with $$\mathcal{L}$$-Lipschitz gradient and bounded stochastic gradient variance $$M$$. Fixed-stepsize SGD with $$\alpha = \eta / \mathcal{L}$$ ($$\eta \in (0, 1]$$) satisfies:

$$
\min_{0 \le i \le k} \mathbb{E}\bigl[\lVert \nabla L(\theta_i) \rVert^2\bigr] \le \eta M + \frac{2\mathcal{L}\bigl(L(\theta_0) - L_{\text{low}}\bigr)}{k\eta}.
$$

**Sheet 3 (Question 3)** rigorously captures the motivation behind decoupled weight decay (AdamW):
- For **vanilla SGD** (scalar stepsize $$\alpha$$), weight decay $$\theta^{(k+1)} = (1 - \lambda)\theta^{(k)} - \alpha \nabla L(\theta^{(k)})$$ is **exact-equivalent** to adding the quadratic penalty $$\tilde{L}(\theta) = L(\theta) + \frac{\lambda'}{2}\lVert \theta \rVert_2^2$$ with $$\lambda' = \lambda / \alpha$$.
- For **adaptive optimizers** using diagonal scaling $$M^{(k)} \neq \beta I$$ (such as Adadelta, RMSProp, Adam), **no scalar** $$\lambda'$$ makes $$L_2$$ regularization equivalent to damping $$\theta^{(k)}$$ by $$(1 - \lambda)$$.

### 3.2. NTK, Random Matrix Theory for Hessians, and Architecture Effects

- **Large-width limit & NTK** (Jacot et al.): as width diverges, training behaves like a linearized model around initialization, linking parameter-space Hessian spectra to the Neural Tangent Kernel (NTK).
- **Hessian spectra via RMT** (Pennington & Bahri 2017): using Stieltjes and R-transforms on two-layer nets predicts the fraction of negative Hessian eigenvalues analytically in terms of oversampling $$\tau = \phi = 2n/m$$ and loss level $$\epsilon$$.
- **Architectural smoothing** (Lecture 10):
  - **ResNet skip connections** dramatically flatten 1D/2D loss-landscape slices (Li et al. 2018) and yield Sobolev approximation results for ResNet-MLPs (Liu 2024).
  - **Pre-LayerNorm** stabilizes gradient magnitudes across depth compared to Post-LayerNorm in Transformers (Xiong et al. 2020).
  - **Dropout** smooths landscapes on classical vision architectures but shows reduced benefit for LLMs (Liu et al. 2025).

---

## 4. What Networks Learn: Adversarial Attacks & Generative Models (Lectures 11–13, Sheet 4)

- **Multi-resolution filters & Attention Sinks** (Lecture 11): early CNN layers learn localized Fourier/Wavelet-like filters (with curvelets near-optimal in 2D), while softmax attention layers in LLMs exhibit **Attention Sinks** (Zhang et al. 2025) where specific tokens absorb excess probability mass.
- **Scattering Transform** (Mallat 2012–13): cascaded deterministic wavelet transforms with modulus and averaging yield a **Lipschitz-continuous** representation stable to small deformations with rapid energy decay across depth.
- **FGSM Adversarial Robustness** (Lecture 12, Sheet 4): for a one-layer softmax classifier $$\hat{y} = \operatorname{SM}(Wx)$$ under cross-entropy loss, every FGSM perturbation $$\varepsilon > 0$$ satisfies $$L(x^*, y) \ge L(x, y)$$. For a two-layer ReLU net $$\hat{y} = \operatorname{SM}(V\sigma(Wx))$$, the same holds whenever $$\varepsilon < \lvert Wx \rvert_{\min} / \lVert W \rVert_\infty$$ (preserving ReLU activation signs).
- **Generative models** (Lecture 13, Sheet 4): mathematical overview of Autoencoders, GANs, and **Diffusion Models** (with a companion diffusion Colab linked from Sheet 4).

---

## 5. PINNs & Sparse / Efficient Networks (Lectures 14–15)

### 5.1. Generalization Error Bounds for Physics-Informed Neural Networks

For an abstract PDE $$D(u) = f$$ and residual $$R_\theta = D(u_\theta^*) - f$$ evaluated at $$N$$ collocation points $$S = \{y_n\}_{n=1}^N \subset \Omega$$ with quadrature error $$E_T = \bigl(\sum_{n=1}^N w_n \lvert R_{\theta^*}(y_n) \rvert^p\bigr)^{1/p}$$, well-posedness and a quadrature rule of order $$\alpha$$ give:

$$
E_G = \lVert u - u_\theta^* \rVert_X \le C_{\text{pde}} E_T + C_{\text{pde}} C_{\text{quad}}^{1/p} N^{-\alpha / p}.
$$

Adaptive collocation sampling strategies:
- **RAD** (Wu et al. 2023): resample points with density proportional to $$\lvert R_\theta(x) \rvert^k / \mathbb{E}[\lvert R_\theta(x) \rvert^k] + c$$.
- **PINNACLE** (Lau et al. 2024): leverage the empirical NTK $$\Theta_t$$ to select collocation and experimental points jointly and tighten $$E_G$$.

### 5.2. Lottery Ticket Hypothesis & Stable Sparse Activations

- **Existence proof** (Malach et al. 2020): given a target network $$F$$ of depth $$\ell$$ and width $$n$$, a random network $$G$$ of depth $$2\ell$$ and width polynomial in $$(d, n, \ell, \varepsilon^{-1}, \log(1/\delta))$$ contains with high probability a subnetwork $$\tilde{G}$$ approximating $$F$$ uniformly within $$\varepsilon$$ with no direct training.
- **Sparsity-inducing activations at EoC** (Price et al. 2021): shifted ReLU ($$\operatorname{ReLU}_\tau$$) and soft thresholding ($$\operatorname{ST}_\tau$$) become unstable under $$\chi_1 = 1$$ (since $$V'(q^*) = 1$$ and $$V''(q^*) > 0$$). Adding magnitude clipping—**Clipped Soft Thresholding** $$\operatorname{CST}_{\tau,m}$$—restores stable Gaussian-process propagation and achieves **93–95% MNIST accuracy at 80–85% sparsity**.

---

## 6. Map of the 16 Oxford C6.5 Lectures & Mini-Projects

| Theme | Lectures | Core Topics | Problem Sheet |
| :--- | :--- | :--- | :--- |
| Foundations & Approximation | Lec 1–3 | LeNet-5, MNIST, backprop, Telgarsky, Yarotsky, Poggio, ReLU partitions | Sheet 1 |
| NLP, Attention & Init | Lec 4–6 | Attention, Edge of Chaos $$\chi_1$$, Jacobian spectra, rank-collapse & *Mind the Gap* | Sheet 2 |
| Optimization & Landscape | Lec 7–10 | SGD, Adam/Adadelta, weight decay, NTK, Hessian RMT, ResNet, Pre-LN vs Post-LN | Sheet 3 |
| Features, Attacks & GenAI | Lec 11–13 | Wavelets/curvelets, Attention Sinks, Scattering, FGSM, LLM jailbreaks, AE/GAN/Diffusion | Sheet 4 (diffusion code) |
| PINNs & Sparsity | Lec 14–15 | PINN error bounds, RAD/PINNACLE, Lottery Ticket, pruning, LoRA/GaLore, $$\operatorname{CST}_{\tau,m}$$ | — |
| Synthesis | Lec 16 | Building a strong NeurIPS-style mini-project report | 3 sample mini-projects |

Three **example mini-projects** are available on the course hub: *Data Augmentation*, *Optimisation*, and *Robustness*.

---

## 7. Self-Check Exercises (Adapted from Problem Sheets 1 & 3)

**Exercise 1 (Sheet 1 — Yarotsky's Interpolation of $$x^2$$).**
Let $$f_m$$ be the piecewise-linear interpolant of $$f(x) = x^2$$ on $$[0, 1]$$ at $$2^m + 1$$ equispaced knots $$k \cdot 2^{-m}$$ ($$k = 0, \dots, 2^m$$). Prove that $$\max_{x \in [0, 1]} \lvert x^2 - f_m(x) \rvert = 2^{-2m-2}$$.

<details markdown="1">
<summary>Show solution</summary>

On each subinterval $$[x_k, x_{k+1}]$$ of length $$h = 2^{-m}$$, the error $$e(x) = f_m(x) - x^2$$ is a downward-opening parabola vanishing at both endpoints $$x_k$$ and $$x_{k+1}$$, so:

$$
e(x) = (x - x_k)(x_{k+1} - x), \qquad x \in [x_k, x_{k+1}].
$$

Its maximum is attained at the midpoint $$x = \frac{x_k + x_{k+1}}{2}$$ and equals:

$$
\max_{x \in [x_k, x_{k+1}]} e(x) = \left(\frac{h}{2}\right)^2 = \frac{h^2}{4} = \frac{2^{-2m}}{4} = 2^{-2m-2}.
$$

Since this bound is identical on every subinterval, $$\lVert x^2 - f_m \rVert_\infty = 2^{-2m-2}$$.
</details>

**Exercise 2 (Sheet 3 — Decoupled Weight Decay vs. $$L_2$$ Penalty Under Diagonal Scaling).**
Prove that for an adaptive update $$\theta^{(k+1)} = \theta^{(k)} - \alpha M^{(k)} \nabla L(\theta^{(k)})$$ with diagonal scaling $$M^{(k)} \neq \beta I$$, there exists no scalar $$\lambda'$$ such that running the update without weight decay on $$\tilde{L}(\theta) = L(\theta) + \frac{\lambda'}{2}\lVert \theta \rVert_2^2$$ equals running weight decay $$\theta^{(k+1)} = (1 - \lambda)\theta^{(k)} - \alpha M^{(k)} \nabla L(\theta^{(k)})$$ with $$\lambda > 0$$.

<details markdown="1">
<summary>Show solution</summary>

Since $$\nabla \tilde{L}(\theta) = \nabla L(\theta) + \lambda' \theta$$, running the adaptive update without weight decay on $$\tilde{L}$$ gives:

$$
\theta^{(k+1)} = \bigl(I - \alpha \lambda' M^{(k)}\bigr)\theta^{(k)} - \alpha M^{(k)} \nabla L(\theta^{(k)}).
$$

Matching $$(1 - \lambda)\theta^{(k)} - \alpha M^{(k)} \nabla L(\theta^{(k)})$$ for all $$\theta^{(k)}$$ requires:

$$
I - \alpha \lambda' M^{(k)} = (1 - \lambda) I \iff \alpha \lambda' M^{(k)} = \lambda I.
$$

Because $$\alpha > 0$$ and $$\lambda > 0$$, this forces $$M^{(k)} = \frac{\lambda}{\alpha \lambda'} I$$, contradicting $$M^{(k)} \neq \beta I$$.
</details>
