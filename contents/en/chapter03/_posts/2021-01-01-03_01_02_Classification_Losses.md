---
layout: post
title: 03-01-02 Classification Losses and Choosing a Loss
chapter: '03'
order: 4
owner: Deep Learning Course
lang: en
categories:
- chapter03
---

> *Why do we never train a softmax classifier with Mean Squared Error? Try computing the gradient of MSE through a sigmoid when the network is dead wrong ($$y = 1, \hat{y} = 0.01$$): the sigmoid derivative $$\hat{y}(1-\hat{y}) \approx 0.01$$ nearly zeroes out the error signal! Cross-entropy cancels that saturation factor completely.*

## Key ideas: Classification Losses & Information Geometry

1. **Binary Cross-Entropy (Log Loss)**: Measures negative log-likelihood of a Bernoulli output; paired with sigmoid, its logit gradient is simply $$\hat{p} - y$$, delivering maximum corrective push when the model is confidently wrong.
2. **Categorical & Sparse Cross-Entropy**: Generalizes BCE to $$K$$ mutually exclusive classes via $$-\sum_k y_k \log p_k$$; sparse cross-entropy avoids materializing huge one-hot vectors by indexing directly into the true class's log-probability.
3. **KL Divergence (Distillation & Soft Targets)**: Measures directed divergence $$D_{\text{KL}}(p \| q) = \sum_k p_k \log(p_k / q_k)$$, essential when training student models to match a teacher's soft probability distribution.
4. **Hinge & Margin Losses**: Push the true class score above competing classes by a fixed geometric margin (e.g., $$\max(0, 1 - y z)$$), prioritizing decision-boundary separation over calibrated probabilities.

### Worked example: Computing Multi-Class Cross-Entropy and Its Logit Gradient

Suppose a 3-class classifier outputs logits $$\mathbf{z} = [2.0, 1.0, 0.0]$$ for an example whose true label is Class 1 (one-hot $$\mathbf{y} = [0, 1, 0]$$). Use $$e^2 \approx 7.389, e^1 \approx 2.718, e^0 = 1.000$$.

1. **Compute Softmax Probabilities $$\mathbf{p} = \text{softmax}(\mathbf{z})$$**:
   $$Z = 7.389 + 2.718 + 1.000 = 11.107$$
   $$p_0 = \frac{7.389}{11.107} \approx 0.6653, \quad p_1 = \frac{2.718}{11.107} \approx 0.2447, \quad p_2 = \frac{1.000}{11.107} \approx 0.0900$$
2. **Compute Categorical Cross-Entropy Loss**:
   Only the true class ($$k = 1$$) contributes:
   $$L = -\ln(p_1) = -\ln(0.2447) \approx 1.4076\text{ nats}$$
   (Equivalently via LogSumExp: $$L = \ln(11.107) - z_1 = 2.4076 - 1.0 = 1.4076$$.)
3. **Compute Exact Logit Gradient $$\frac{\partial L}{\partial \mathbf{z}} = \mathbf{p} - \mathbf{y}$$**:
   $$\frac{\partial L}{\partial \mathbf{z}} = \begin{bmatrix} 0.6653 - 0 \\ 0.2447 - 1 \\ 0.0900 - 0 \end{bmatrix} = \begin{bmatrix} +0.6653 \\ -0.7553 \\ +0.0900 \end{bmatrix}$$
   Check the zero-sum conservation law: $$0.6653 - 0.7553 + 0.0900 = 0.0000$$. One gradient step pushes the true logit $$z_1$$ **up** by $$+0.7553\eta$$ while pushing wrong logits $$z_0, z_2$$ **down** in exact proportion to their erroneous probabilities!

## Loss Functions for Binary Classification

<div class="reel-video" style="text-align:center;margin:1.5rem 0;">
<video controls playsinline preload="metadata" style="width:100%;max-width:360px;height:auto;aspect-ratio:9/16;border-radius:8px;background:#060b18;" src="{{ site.baseurl }}/public/videos/reels/loss-isometric-crossentropy.mp4"></video>
</div>

67-second narrated visual walkthrough (Vietnamese voiceover): explaining why MSE paired with Sigmoid stalls on confident wrong predictions, plotting the $$-\ln(p)$$ Cross-Entropy penalty, showing how saturation cancels to yield $$\partial \mathcal{L}/\partial z = p - y$$, and morphing a flat MSE plateau into a 3D isometric convex Cross-Entropy bowl.

### 1. Binary Cross-Entropy (Log Loss)

**Formula:**

$$\mathcal{L}_{\text{BCE}}(\hat{y}, y) = -[y \log(\hat{y}) + (1-y) \log(1-\hat{y})]$$

where:
- $$y \in \{0, 1\}$$ is the true label
- $$\hat{y} \in (0, 1)$$ is the predicted probability

**Cost function:**

$$J_{\text{BCE}} = -\frac{1}{m} \sum_{i=1}^{m} [y^{(i)} \log(\hat{y}^{(i)}) + (1-y^{(i)}) \log(1-\hat{y}^{(i)})]$$

**Intuition:**
- If $$y = 1$$: Loss is $$-\log(\hat{y})$$, minimized when $$\hat{y} \to 1$$
- If $$y = 0$$: Loss is $$-\log(1-\hat{y})$$, minimized when $$\hat{y} \to 0$$

**Properties:**
- Based on maximum likelihood estimation
- Smooth and differentiable
- Well-suited for gradient-based optimization
- Heavily penalizes confident wrong predictions

**Derivative (with sigmoid output):**

For output layer with sigmoid: $$\hat{y} = \sigma(z)$$

$$\frac{\partial \mathcal{L}_{\text{BCE}}}{\partial z} = \hat{y} - y$$

This remarkably simple derivative makes training efficient!

**Use cases:**
- **Binary classification**: Is this image a cat or dog?
- Output layer with sigmoid activation

**Advantages:**
- Proper probabilistic interpretation
- Strong gradients for wrong predictions
- Well-suited for sigmoid outputs

**Disadvantages:**
- Can produce very large losses for confident wrong predictions
- Requires predicted probabilities (not logits directly)

### 2. Hinge Loss (SVM Loss)

**Formula:**

$$\mathcal{L}_{\text{Hinge}}(\hat{y}, y) = \max(0, 1 - y \cdot \hat{y})$$

where $$y \in \{-1, +1\}$$ and $$\hat{y}$$ is the raw score (not probability).

**Properties:**
- Used in Support Vector Machines
- Encourages margin maximization
- Not differentiable at $$y \cdot \hat{y} = 1$$

**Use cases:**
- Binary classification with SVM-like objectives
- When you want maximum margin classifiers

## Loss Functions for Multi-Class Classification

### 1. Categorical Cross-Entropy

**Formula:**

$$\mathcal{L}_{\text{CCE}}(\hat{\mathbf{y}}, \mathbf{y}) = -\sum_{c=1}^{C} y_c \log(\hat{y}_c)$$

where:
- $$\mathbf{y}$$ is the true label in **one-hot encoding**: $$y_c \in \{0, 1\}$$, $$\sum_c y_c = 1$$
- $$\hat{\mathbf{y}}$$ is the predicted probability distribution: $$\hat{y}_c \in (0, 1)$$, $$\sum_c \hat{y}_c = 1$$
- $$C$$ is the number of classes

**Cost function:**

$$J_{\text{CCE}} = -\frac{1}{m} \sum_{i=1}^{m} \sum_{c=1}^{C} y_c^{(i)} \log(\hat{y}_c^{(i)})$$

**Simplified form** (since only one $$y_c = 1$$):

$$\mathcal{L}_{\text{CCE}} = -\log(\hat{y}_{c^*})$$

where $$c^*$$ is the true class.

**Derivative (with softmax output):**

For softmax output: $$\hat{\mathbf{y}} = \text{softmax}(\mathbf{z})$$

$$\frac{\partial \mathcal{L}_{\text{CCE}}}{\partial z_j} = \hat{y}_j - y_j$$

Again, remarkably simple!

**Use cases:**
- **Multi-class classification**: Digit recognition (MNIST), image classification (ImageNet)
- Output layer with softmax activation

**Advantages:**
- Proper probabilistic framework
- Standard for multi-class problems
- Simple gradients with softmax

**Disadvantages:**
- Requires one-hot encoded labels
- Can be numerically unstable (use log-softmax trick)

### 2. Sparse Categorical Cross-Entropy

**Formula:**

Same as categorical cross-entropy, but accepts integer labels instead of one-hot encoding.

**Input format:**
- $$y \in \{0, 1, \ldots, C-1\}$$ (integer class index)
- $$\hat{\mathbf{y}} \in \mathbb{R}^C$$ (probability distribution)

**Formula:**

$$\mathcal{L}_{\text{SCCE}}(\hat{\mathbf{y}}, y) = -\log(\hat{y}_y)$$

**Use cases:**
- Multi-class classification with integer labels
- Memory-efficient (no need to create one-hot vectors)

### 3. Kullback-Leibler (KL) Divergence

**Formula:**

$$\mathcal{L}_{\text{KL}}(\mathbf{p}, \mathbf{q}) = \sum_{c=1}^{C} p_c \log\left(\frac{p_c}{q_c}\right) = \sum_{c=1}^{C} [p_c \log(p_c) - p_c \log(q_c)]$$

where $$\mathbf{p}$$ is the true distribution and $$\mathbf{q}$$ is the predicted distribution.

**Properties:**
- Measures "distance" between two probability distributions
- Always non-negative
- Not symmetric: $$\text{KL}(p \| q) \neq \text{KL}(q \| p)$$

**Relation to Cross-Entropy:**

$$\text{KL}(p \| q) = H(p, q) - H(p)$$

where $$H(p, q)$$ is cross-entropy and $$H(p)$$ is entropy of $$p$$.

Since $$H(p)$$ is constant (true distribution doesn't change), minimizing KL divergence is equivalent to minimizing cross-entropy.

**Use cases:**
- Variational autoencoders (VAE)
- Distribution matching
- Knowledge distillation

## Practical Considerations

### Numerical Stability

#### Problem: Log of Small Numbers

Computing $$\log(\hat{y})$$ when $$\hat{y}$$ is very close to 0 can cause numerical issues.

#### Solution: Clip Values

```python
epsilon = 1e-7
y_pred_clipped = np.clip(y_pred, epsilon, 1 - epsilon)
loss = -np.mean(y_true * np.log(y_pred_clipped))
```

#### Better Solution: LogSumExp Trick

For cross-entropy with softmax, compute loss directly from logits:

```python
def softmax_cross_entropy(logits, labels):
    """Numerically stable softmax + cross-entropy"""
    # Log-sum-exp trick
    logits_max = np.max(logits, axis=-1, keepdims=True)
    log_sum_exp = logits_max + np.log(np.sum(np.exp(logits - logits_max), axis=-1, keepdims=True))
    log_softmax = logits - log_sum_exp
    
    # Cross-entropy
    return -np.mean(np.sum(labels * log_softmax, axis=-1))
```

### Implementation Examples

```python
import numpy as np

class LossFunctions:
    @staticmethod
    def mse(y_true, y_pred):
        """Mean Squared Error"""
        return np.mean((y_true - y_pred) ** 2)
    
    @staticmethod
    def mae(y_true, y_pred):
        """Mean Absolute Error"""
        return np.mean(np.abs(y_true - y_pred))
    
    @staticmethod
    def binary_crossentropy(y_true, y_pred, epsilon=1e-7):
        """Binary Cross-Entropy"""
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    @staticmethod
    def categorical_crossentropy(y_true, y_pred, epsilon=1e-7):
        """Categorical Cross-Entropy"""
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=-1))
    
    @staticmethod
    def sparse_categorical_crossentropy(y_true, y_pred, epsilon=1e-7):
        """Sparse Categorical Cross-Entropy
        
        y_true: integer labels (m,)
        y_pred: probabilities (m, C)
        """
        m = y_true.shape[0]
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        log_likelihood = -np.log(y_pred[range(m), y_true])
        return np.mean(log_likelihood)
    
    @staticmethod
    def huber(y_true, y_pred, delta=1.0):
        """Huber Loss"""
        error = y_true - y_pred
        is_small_error = np.abs(error) <= delta
        squared_loss = 0.5 * error ** 2
        linear_loss = delta * np.abs(error) - 0.5 * delta ** 2
        return np.mean(np.where(is_small_error, squared_loss, linear_loss))

# Example usage
y_true = np.array([0, 1, 1, 0])
y_pred = np.array([0.1, 0.9, 0.8, 0.3])

print("Binary Cross-Entropy:", LossFunctions.binary_crossentropy(y_true, y_pred))

# Multi-class example
y_true_categorical = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
y_pred_categorical = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7]])

print("Categorical Cross-Entropy:", LossFunctions.categorical_crossentropy(y_true_categorical, y_pred_categorical))
```

## Choosing the Right Loss Function

### Decision Tree

```
Task Type?
├─ Regression
│  ├─ With outliers? → MAE or Huber Loss
│  └─ Without outliers? → MSE
│
├─ Binary Classification
│  ├─ Probabilistic output? → Binary Cross-Entropy
│  └─ Margin-based? → Hinge Loss
│
└─ Multi-class Classification
   ├─ One-hot labels? → Categorical Cross-Entropy
   └─ Integer labels? → Sparse Categorical Cross-Entropy
```

### Quick Reference

| Task | Loss Function | Output Activation |
|------|--------------|-------------------|
| Regression | MSE, MAE, Huber | Linear |
| Binary Classification | Binary Cross-Entropy | Sigmoid |
| Multi-class Classification | Categorical Cross-Entropy | Softmax |
| Multi-label Classification | Binary Cross-Entropy (per label) | Sigmoid (per label) |

## Summary

- **Loss functions** quantify the difference between predictions and true values
- **Regression losses**: MSE (sensitive to outliers), MAE (robust), Huber (balanced)
- **Classification losses**: Cross-entropy (probabilistic, standard choice)
- **Binary classification**: Binary cross-entropy with sigmoid
- **Multi-class classification**: Categorical cross-entropy with softmax
- **Numerical stability** is important when implementing loss functions
- **Choice of loss** should match the task and data characteristics

In the next lesson, we'll learn about gradient descent, the algorithm that uses these loss functions to update network parameters.


## Video tham khảo

- **xem trước** [StatQuest: Logistic Regression](https://www.youtube.com/watch?v=yIYKR4sgzI8) — StatQuest with Josh Starmer, English. Logistic loss for a yes/no label is the binary section.
- [But what is cross-entropy? &#124; Compression is Intelligence Part 2](https://www.youtube.com/watch?v=GlYgs6v2YfU) — 3Blue1Brown, English. Cross-entropy is the multi-class loss, derived from coding length rather than as a formula to memorize.
- [Softmax Regression (C2W3L08)](https://www.youtube.com/watch?v=LLux1SW--oM) — DeepLearningAI, English. Softmax regression is the multi-class head the lesson asks you to choose when labels are one of K classes.
