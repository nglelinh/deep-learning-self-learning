---
layout: post
title: 00-02-01 Vectors and Vector Spaces
chapter: '00'
order: 8
owner: GitHub Copilot
lang: en
categories:
- chapter00
---

> *In 2013, researchers stunned the NLP community by showing that subtracting the vector for "man" from "king" and adding "woman" landed right next to "queen." That wasn't magic—it was vector space geometry: closure under linear combinations, inner products, and low-dimensional subspaces doing their quiet work.*

## Key ideas: Vectors, Subspaces, and Representation Geometry

1. **Vector Spaces & Subspaces (Closure Under Linear Combinations)**: Defines the ambient space $$\mathbb{R}^n$$ where feature embeddings live, and explains why the set of all outputs of a linear layer forms a structured subspace (its column space).
2. **Inner Products, Norms, and Angles (Similarity Metrics)**: Measures vector length ($$L_2$$ norm for weight decay, $$L_1$$ norm for sparsity) and directional alignment via cosine similarity $$\cos\theta = \frac{\mathbf{u}\cdot\mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}$$, the core operation inside Transformer self-attention.
3. **Linear Independence & Span (Redundancy vs. Expressivity)**: Distinguishes genuinely new feature directions from redundant linear combinations; linearly dependent neurons waste parameters without expanding the spanned subspace.
4. **Basis & Dimension (Intrinsic Degrees of Freedom)**: Establishes the minimum number of coordinate axes needed to reconstruct every point in a subspace—the foundation of low-rank adaptation (LoRA) and manifold learning.

### Worked example: Testing Linear Independence, Projection, and Cosine Similarity

Given two embedding vectors in $$\mathbb{R}^3$$, $$\mathbf{u} = \begin{bmatrix} 1 \\ 2 \\ 2 \end{bmatrix}$$ and $$\mathbf{v} = \begin{bmatrix} 2 \\ 1 \\ -2 \end{bmatrix}$$, and a query vector $$\mathbf{q} = \begin{bmatrix} 4 \\ 5 \\ 2 \end{bmatrix}$$:

1. **Compute Norms and Dot Product of $$\mathbf{u}$$ and $$\mathbf{v}$$**:
   $$\|\mathbf{u}\| = \sqrt{1^2 + 2^2 + 2^2} = \sqrt{9} = 3, \qquad \|\mathbf{v}\| = \sqrt{2^2 + 1^2 + (-2)^2} = \sqrt{9} = 3$$
   $$\mathbf{u} \cdot \mathbf{v} = (1)(2) + (2)(1) + (2)(-2) = 2 + 2 - 4 = 0$$
   Because $$\mathbf{u} \cdot \mathbf{v} = 0$$ and both are nonzero, $$\mathbf{u}$$ and $$\mathbf{v}$$ are **orthogonal** and therefore linearly independent!
2. **Project $$\mathbf{q}$$ Onto the 2D Subspace $$\text{span}\{\mathbf{u}, \mathbf{v}\}$$**:
   Since $$\mathbf{u} \perp \mathbf{v}$$, the orthogonal projection splits cleanly:
   $$\mathbf{q}\cdot\mathbf{u} = 4(1) + 5(2) + 2(2) = 18 \implies c_1 = \frac{\mathbf{q}\cdot\mathbf{u}}{\|\mathbf{u}\|^2} = \frac{18}{9} = 2$$
   $$\mathbf{q}\cdot\mathbf{v} = 4(2) + 5(1) + 2(-2) = 9 \implies c_2 = \frac{\mathbf{q}\cdot\mathbf{v}}{\|\mathbf{v}\|^2} = \frac{9}{9} = 1$$
   $$\text{proj}_S(\mathbf{q}) = 2\mathbf{u} + 1\mathbf{v} = \begin{bmatrix} 2 \\ 4 \\ 4 \end{bmatrix} + \begin{bmatrix} 2 \\ 1 \\ -2 \end{bmatrix} = \begin{bmatrix} 4 \\ 5 \\ 2 \end{bmatrix} = \mathbf{q}$$
3. **Geometric Conclusion**:
   The residual $$\mathbf{q} - \text{proj}_S(\mathbf{q}) = \mathbf{0}$$, proving $$\mathbf{q}$$ lies strictly inside $$\text{span}\{\mathbf{u}, \mathbf{v}\}$$. Thus $$\{\mathbf{u}, \mathbf{v}, \mathbf{q}\}$$ is linearly dependent and spans only a 2D plane inside $$\mathbb{R}^3$$.

This lesson introduces vectors, vector spaces, and fundamental concepts that form the foundation for understanding linear algebra in deep-learning contexts.

---

## Vectors and Vector Spaces ($$\mathbb{R}^n$$)

### What is a Vector?

- **Vectors:** Think of a vector as an arrow in space, representing both a direction and a magnitude (length). Mathematically, it's an ordered list of numbers, like coordinates. For example, a vector in 2D space could be $$\mathbf{v} = \begin{pmatrix} 3 \\ 4 \end{pmatrix}$$, meaning 3 units along the x-axis and 4 units along the y-axis.

- **Geometric vs Algebraic View:**
  - **Geometric:** Vectors are arrows with direction and magnitude
  - **Algebraic:** Vectors are ordered lists of real numbers

### Vector Spaces

- **Vector Space ($$\mathbb{R}^n$$):** This is the collection of all possible vectors that have $$n$$ components (numbers). For instance, $$\mathbb{R}^2$$ includes all 2-component vectors, representing all points or arrows in a 2D plane.

- **Examples:**
  - $$\mathbb{R}^2 = \left\{\begin{pmatrix} x \\ y \end{pmatrix} : x, y \in \mathbb{R}\right\}$$ (the plane)
  - $$\mathbb{R}^3 = \left\{\begin{pmatrix} x \\ y \\ z \end{pmatrix} : x, y, z \in \mathbb{R}\right\}$$ (3D space)

### Vector Operations

**Vector Addition:**
$$\mathbf{u} + \mathbf{v} = \begin{pmatrix} u_1 \\ u_2 \\ \vdots \\ u_n \end{pmatrix} + \begin{pmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{pmatrix} = \begin{pmatrix} u_1 + v_1 \\ u_2 + v_2 \\ \vdots \\ u_n + v_n \end{pmatrix}$$

**Scalar Multiplication:**
$$c\mathbf{v} = c \begin{pmatrix} v_1 \\ v_2 \\ \vdots \\ v_n \end{pmatrix} = \begin{pmatrix} cv_1 \\ cv_2 \\ \vdots \\ cv_n \end{pmatrix}$$

---

## Linear Independence, Basis, and Dimension

### Linear Independence

A set of vectors $$\{\mathbf{v}_1, \mathbf{v}_2, \ldots, \mathbf{v}_k\}$$ is **linearly independent** if the only solution to:

$$c_1\mathbf{v}_1 + c_2\mathbf{v}_2 + \cdots + c_k\mathbf{v}_k = \mathbf{0}$$

is $$c_1 = c_2 = \cdots = c_k = 0$$.

**Intuitive Understanding:** A set of vectors is "linearly independent" if no vector in the set can be created by scaling and adding the other vectors in the set. They all point in "different enough" directions.

**Example in $$\mathbb{R}^2$$:**
- $$\mathbf{v}_1 = \begin{pmatrix} 1 \\ 0 \end{pmatrix}$$ and $$\mathbf{v}_2 = \begin{pmatrix} 0 \\ 1 \end{pmatrix}$$ are linearly independent
- $$\mathbf{v}_1 = \begin{pmatrix} 1 \\ 2 \end{pmatrix}$$ and $$\mathbf{v}_2 = \begin{pmatrix} 2 \\ 4 \end{pmatrix}$$ are linearly dependent (since $$\mathbf{v}_2 = 2\mathbf{v}_1$$)

### Basis

A **basis** for a vector space is a minimal set of linearly independent vectors that can be combined (scaled and added) to create *any* other vector in that space. It's like a fundamental set of building blocks.

**Properties of a Basis:**
1. The vectors are linearly independent
2. They span the entire vector space
3. Every vector in the space can be written uniquely as a linear combination of basis vectors

**Standard Basis for $$\mathbb{R}^n$$:**
$$\mathbf{e}_1 = \begin{pmatrix} 1 \\ 0 \\ \vdots \\ 0 \end{pmatrix}, \mathbf{e}_2 = \begin{pmatrix} 0 \\ 1 \\ \vdots \\ 0 \end{pmatrix}, \ldots, \mathbf{e}_n = \begin{pmatrix} 0 \\ 0 \\ \vdots \\ 1 \end{pmatrix}$$

### Dimension

The **dimension** of a vector space is simply the number of vectors in any of its bases. It tells you how many independent directions are needed to describe the space.

- $$\dim(\mathbb{R}^2) = 2$$
- $$\dim(\mathbb{R}^3) = 3$$
- $$\dim(\mathbb{R}^n) = n$$

---

## Norms of Vectors

A **norm** is a function that assigns a "length" or "size" to a vector. It generalizes the concept of distance from the origin.

### Properties of Norms

Any norm $$\|\cdot\|$$ must satisfy three properties:

1. **Non-negativity:** $$\|\mathbf{x}\| \geq 0$$, and $$\|\mathbf{x}\| = 0$$ if and only if $$\mathbf{x} = \mathbf{0}$$
2. **Homogeneity:** $$\|t\mathbf{x}\| = \vert t\vert  \|\mathbf{x}\|$$ for any scalar $$t$$
3. **Triangle Inequality:** $$\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$$

### Common Norms

**Euclidean Norm (L2 Norm):**
$$\|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2} = \sqrt{x_1^2 + x_2^2 + \cdots + x_n^2}$$

This is the "ordinary" distance we're familiar with.

**Manhattan Norm (L1 Norm):**
$$\|\mathbf{x}\|_1 = \sum_{i=1}^n |x_i| = |x_1| + |x_2| + \cdots + |x_n|$$

Also called "taxicab norm" - the distance a taxi would travel in a city with a grid layout.

**Maximum Norm (L∞ Norm):**
$$\|\mathbf{x}\|_\infty = \max_{i} |x_i|$$

The largest component in absolute value.

**Example:** For $$\mathbf{x} = \begin{pmatrix} 3 \\ -4 \\ 1 \end{pmatrix}$$:
- $$\|\mathbf{x}\|_2 = \sqrt{3^2 + (-4)^2 + 1^2} = \sqrt{26} \approx 5.1$$
- $$\|\mathbf{x}\|_1 = \vert 3\vert  + \vert -4\vert  + \vert 1\vert  = 8$$
- $$\|\mathbf{x}\|_\infty = \max\{\vert 3\vert , \vert -4\vert , \vert 1\vert \} = 4$$

---

## Inner Products (Dot Product)

The **dot product** (or inner product) is the most common way to multiply two vectors, producing a scalar result.

### Definition

For two vectors $$\mathbf{x}$$ and $$\mathbf{y}$$ in $$\mathbb{R}^n$$:

$$\mathbf{x}^T \mathbf{y} = \mathbf{x} \cdot \mathbf{y} = \sum_{i=1}^n x_i y_i = x_1 y_1 + x_2 y_2 + \cdots + x_n y_n$$

### Geometric Interpretation

$$\mathbf{x} \cdot \mathbf{y} = \|\mathbf{x}\| \|\mathbf{y}\| \cos \theta$$

where $$\theta$$ is the angle between the vectors.

### Properties

1. **Commutative:** $$\mathbf{x} \cdot \mathbf{y} = \mathbf{y} \cdot \mathbf{x}$$
2. **Distributive:** $$\mathbf{x} \cdot (\mathbf{y} + \mathbf{z}) = \mathbf{x} \cdot \mathbf{y} + \mathbf{x} \cdot \mathbf{z}$$
3. **Homogeneous:** $$(c\mathbf{x}) \cdot \mathbf{y} = c(\mathbf{x} \cdot \mathbf{y})$$

### Special Cases

- **Orthogonal vectors:** $$\mathbf{x} \cdot \mathbf{y} = 0$$ (perpendicular)
- **Parallel vectors:** $$\mathbf{x} \cdot \mathbf{y} = \pm \|\mathbf{x}\| \|\mathbf{y}\|$$
- **Self dot product:** $$\mathbf{x} \cdot \mathbf{x} = \|\mathbf{x}\|_2^2$$

### Example

For $$\mathbf{x} = \begin{pmatrix} 1 \\ 2 \end{pmatrix}$$ and $$\mathbf{y} = \begin{pmatrix} 3 \\ 4 \end{pmatrix}$$:

$$\mathbf{x}^T \mathbf{y} = (1)(3) + (2)(4) = 3 + 8 = 11$$

---

## Applications in Deep Learning

Understanding vectors and vector spaces is important for deep-learning because:

1. **Decision Variables:** Deep Learning problems often involve finding the best values for multiple variables, naturally represented as vectors.

2. **Gradients:** The gradient of a function is a vector pointing in the direction of steepest increase.

3. **Constraints:** Linear constraints in deep-learning can be expressed using dot products: $$\mathbf{a}^T \mathbf{x} \leq b$$.

4. **Distance and Similarity:** Different norms provide different ways to measure distances between solutions or the size of changes.

5. **Orthogonality:** Many deep-learning concepts rely on perpendicularity, such as the relationship between gradients and level curves.

6. **Linear Combinations:** Feasible regions are often defined as linear combinations of vectors (convex hulls, cones, etc.).

The vector space framework provides the mathematical foundation for formulating and solving deep-learning problems systematically.

## Video tham khảo

- **xem trước** [Vectors &#124; Chapter 1, Essence of linear algebra](https://www.youtube.com/watch?v=fNk_zzaMoSs) — 3Blue1Brown, English. What a vector is, before span, basis, and dimension.
- [Linear combinations, span, and basis vectors &#124; Chapter 2, Essence of linear algebra](https://www.youtube.com/watch?v=k7RM-ot2NWY) — 3Blue1Brown, English. Linear combinations, span, and basis are the independence and dimension section of this lesson.
- [Dot products and duality &#124; Chapter 9, Essence of linear algebra](https://www.youtube.com/watch?v=LyGKycYT2v0) — 3Blue1Brown, English. The dot product here is the inner product in the lesson; the Euclidean norm is the length it induces.
