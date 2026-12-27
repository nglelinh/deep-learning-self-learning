---
layout: post
title: 00-05 Practice Quiz - Mathematical Foundations
chapter: '00'
order: 24
owner: "Deep Learning Course"
lang: en
categories:
- chapter00
---

This self-check reviews the four mathematical foundations in Chapter 00: multivariable calculus, linear algebra, real analysis, and probability theory.

## 1. Formula Reference

- **Chain rule and Jacobian:** for $$h(x) = g(f(x))$$, $$J_h(x) = J_g(f(x)) J_f(x)$$.
- **Second-order Taylor expansion:** $$f(x + \Delta x) \approx f(x) + \nabla f(x)^\top \Delta x + \frac{1}{2}\Delta x^\top H_f(x)\Delta x$$.
- **Matrix norms and eigendecomposition:** for symmetric $$A = Q\Lambda Q^\top$$, $$\det(A) = \prod_i \lambda_i$$ and $$\text{tr}(A) = \sum_i \lambda_i$$; $$A \succeq 0$$ iff $$\lambda_i \ge 0$$ for all $$i$$.
- **Lipschitz continuity:** $$\Vert f(x) - f(y)\Vert \le L \Vert x - y\Vert$$ implies uniform continuity.
- **Bayes' rule and expectation:** $$P(A \mid B) = \frac{P(B \mid A)P(A)}{P(B)}$$, $$\text{Var}(aX + b) = a^2 \text{Var}(X)$$.

## 2. Self-Check Questions

### Part A: Calculus

1. **Q1.** Let $$f(x, y) = x^2 y + e^{xy}$$. Compute $$\nabla f(1, 0)$$.
2. **Q2.** For a differentiable function $$f: \mathbb{R}^d \to \mathbb{R}$$, in which unit direction $$u$$ is the directional derivative $$D_u f(x)$$ maximized?
3. **Q3.** If $$H_f(x^*)$$ has one positive eigenvalue and one negative eigenvalue at a stationary point $$\nabla f(x^*) = 0$$, what type of critical point is $$x^*$$?

### Part B: Linear Algebra

4. **Q4.** If $$A \in \mathbb{R}^{3 \times 4}$$ and $$B \in \mathbb{R}^{4 \times 2}$$, what are the shape and maximum possible rank of $$AB$$?
5. **Q5.** Let $$A = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}$$. Find its eigenvalues and determine whether $$A$$ is positive definite.
6. **Q6.** Why is the squared Frobenius norm $$\Vert W \Vert_F^2 = \sum_{i,j} W_{ij}^2$$ differentiable everywhere with gradient $$2W$$?

### Part C: Real Analysis and Topology

7. **Q7.** Is $$f(x) = x^2$$ uniformly continuous on $$[0, 2]$$? Is it uniformly continuous on $$\mathbb{R}$$?
8. **Q8.** State the Weierstrass Extreme Value Theorem and explain why compactness (closed and bounded in $$\mathbb{R}^d$$) guarantees a global minimizer exists.

### Part D: Probability and Statistics

9. **Q9.** For independent random variables $$X, Y$$ with $$\text{Var}(X) = 4$$ and $$\text{Var}(Y) = 9$$, compute $$\text{Var}(2X - Y + 5)$$.
10. **Q10.** Show why minimizing cross-entropy $$-\sum_{i=1}^N \ln \hat{p}_{i, y_i}$$ is equivalent to maximum likelihood estimation under a categorical observation model.

## 3. Concise Solutions

- **Q1:** $$\frac{\partial f}{\partial x} = 2xy + y e^{xy}$$, $$\frac{\partial f}{\partial y} = x^2 + x e^{xy}$$. At $$(1,0)$$: $$\nabla f(1,0) = (0, 2)^\top$$.
- **Q2:** $$u = \frac{\nabla f(x)}{\Vert \nabla f(x)\Vert_2}$$ (when $$\nabla f(x) \neq 0$$), giving $$D_u f(x) = \Vert \nabla f(x)\Vert_2$$.
- **Q3:** A **saddle point** (indefinite Hessian).
- **Q4:** Shape is $$3 \times 2$$; $$\text{rank}(AB) \le \min(3, 4, 2) = 2$$.
- **Q5:** Characteristic polynomial $$(3-\lambda)^2 - 1 = 0 \implies \lambda_1 = 4, \lambda_2 = 2$$. Since both eigenvalues are strictly positive and $$A$$ is symmetric, $$A \succ 0$$.
- **Q6:** $$\Vert W \Vert_F^2$$ is a smooth quadratic sum over individual entries: $$\frac{\partial}{\partial W_{ij}} \sum_{u,v} W_{uv}^2 = 2 W_{ij}$$.
- **Q7:** Uniformly continuous on the compact interval $$[0,2]$$ (with Lipschitz constant $$4$$), but **not** uniformly continuous on $$\mathbb{R}$$ because $$\vert (x+\delta)^2 - x^2\vert = \vert 2x\delta + \delta^2\vert$$ grows unboundedly with $$\vert x\vert$$.
- **Q8:** Every continuous real-valued function on a non-empty compact set attains its minimum and maximum. Without compactness, an infimum may not be attained (e.g., $$e^{-x}$$ on $$\mathbb{R}$$).
- **Q9:** $$\text{Var}(2X - Y + 5) = 4\text{Var}(X) + 1\text{Var}(Y) = 16 + 9 = 25$$.
- **Q10:** Under $$y_i \sim \text{Categorical}(\hat{p}_i)$$, $$p(y_1,\dots,y_N \mid X;\theta) = \prod_{i=1}^N \hat{p}_{i, y_i}$$. Taking the negative logarithm gives $$-\sum_{i=1}^N \ln \hat{p}_{i, y_i}$$.
