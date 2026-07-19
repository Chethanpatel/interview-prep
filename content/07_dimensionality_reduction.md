# Chapter 7: Dimensionality Reduction — PCA

> "Simplifying a dataset means finding the fewest, most meaningful axes that explain the most variation." — Adapted

High-dimensional data is noisy and hard to visualize. PCA (Principal Component Analysis) finds new **orthogonal axes** that capture maximum variance, ranked by importance.

---

## 7.1 Intuition First

Imagine measuring 1000 people on height, weight, shoe size, etc. Many features are correlated (tall → heavy). PCA finds a **single combined axis** ("size") that captures most of the variation, then a second orthogonal axis ("shape"), and so on. You keep the top few and discard the rest — losing little information.

Think of it as **rotating** your coordinate system so the data spreads out most along the first new axis.

### 🎯 Visual Metaphor

A cloud of points shaped like a flattened pancake in 3D. PCA axis 1 = long direction of pancake (most spread), axis 2 = short direction (less spread), axis 3 = thin direction (almost no spread). Drop axis 3 → keep 99% of info in 2D.

---

## 7.2 Formal Definition

PCA computes the **eigenvectors** of the covariance matrix of (centered) data. These eigenvectors are the **principal components (PCs)**; their **eigenvalues** measure how much variance each PC captures.

Given data matrix $\mathbf{X}$ (n samples × p features), centered:

1. **Center**: subtract column means → $\mathbf{X}_c$
2. **Covariance matrix**: $\mathbf{C} = \frac{1}{n-1} \mathbf{X}_c^T \mathbf{X}_c$ (p × p)
3. **Eigendecomposition**: $\mathbf{C}\mathbf{v}_k = \lambda_k \mathbf{v}_k$
   - $\mathbf{v}_k$ = $k$-th principal component (unit vector)
   - $\lambda_k$ = variance along that component
4. **Sort** $\lambda_k$ descending; keep top $k$.
5. **Project**: $\mathbf{Z} = \mathbf{X}_c \mathbf{V}_k$ (n × k reduced data)

### 🔑 Key Properties

| Property | Meaning |
|----------|---------|
| PCs are **orthogonal** | No redundancy between components |
| PC1 captures **max variance** | First eigenvector = largest eigenvalue |
| **Variance explained** | $\frac{\lambda_k}{\sum_j \lambda_j}$ |
| **Cumulative explained** | Sum of top-k ratios |

---

### 🔄 Visual: the PCA pipeline

```mermaid
flowchart LR
    X["Raw data n x p"] --> C["Center columns\n(subtract mean)"]
    C --> COV["Covariance matrix C = Xc^T Xc / (n-1)"]
    COV --> EIG["Eigendecomposition\nC v_k = lambda_k v_k"]
    EIG --> SORT["Sort lambdas desc\nPC1 = largest"]
    SORT --> PROJ["Project Z = Xc · V_k\ntop k components"]
    style COV fill:#efe,stroke:#8a8
    style EIG fill:#eef,stroke:#88a
    style PROJ fill:#fee,stroke:#a88
```

**Read it as**: center → capture variance structure in the covariance matrix → eigen-decompose to get ranked axes → project onto the top-k axes.

## 7.3 Eigenvalues & Eigenvectors — The Math Heart

### 🎯 Intuition

An eigenvector of a matrix is a direction that the matrix only **stretches** (never rotates). The stretch factor is the eigenvalue.

For PCA's covariance matrix, eigenvectors = the "natural axes" of the data ellipse; eigenvalues = how elongated along each axis.

### 📐 Formal Definition

$$\mathbf{A}\mathbf{v} = \lambda \mathbf{v}$$

- $\mathbf{v}$ = eigenvector (direction)
- $\lambda$ = eigenvalue (scale factor)

For covariance $\mathbf{C}$ (symmetric, positive semi-definite): all $\lambda_k \geq 0$, eigenvectors orthogonal.

---

## 7.4 Step-by-Step Dry Run (2D → 1D)

Data (centered): points (2,1), (1,2), (-1,-2), (-2,-1).

**Step 1 — Covariance matrix** (compute):
Mean ≈ (0,0) already centered.

$\mathbf{C} = \frac{1}{n-1}\mathbf{X}^T\mathbf{X}$

$\sum x^2 = 4+1+1+4 = 10$  
$\sum y^2 = 1+4+4+1 = 10$  
$\sum xy = 2+2+2+2 = 8$

$\mathbf{C} = \frac{1}{3}\begin{bmatrix}10 & 8\\ 8 & 10\end{bmatrix} = \begin{bmatrix}3.33 & 2.67\\ 2.67 & 3.33\end{bmatrix}$

**Step 2 — Eigenvalues**:
Solve $\det(\mathbf{C} - \lambda\mathbf{I}) = 0$:

$(3.33-\lambda)^2 - 2.67^2 = 0$  
$3.33-\lambda = \pm 2.67$  
$\lambda_1 = 6.0,\; \lambda_2 = 0.67$

**Step 3 — Eigenvectors**:
For $\lambda_1=6$: $(3.33-6)v_x + 2.67 v_y = 0 \rightarrow -2.67 v_x + 2.67 v_y = 0 \rightarrow v_x = v_y$.  
Unit vector: $\mathbf{v}_1 = [1/\sqrt{2}, 1/\sqrt{2}] \approx [0.707, 0.707]$.

For $\lambda_2=0.67$: $v_x = -v_y \rightarrow \mathbf{v}_2 = [0.707, -0.707]$.

**Step 4 — Variance explained**:
Total = 6.0 + 0.67 = 6.67.  
PC1 explains $6.0/6.67 = 89.9\%$.

**Step 5 — Project** point (2,1) onto PC1:
$z = 2(0.707) + 1(0.707) = 2.12$. One dimension instead of two, keeps 90% of variance.

---

## 7.5 How Many Components to Keep?

| Method | Rule |
|--------|------|
| **Scree plot** | Look for "elbow" where eigenvalues flatten |
| **Cumulative variance** | Keep enough PCs for ≥ 95% (or 90%) explained |
| **Kaiser criterion** | Keep eigenvalues > 1 (correlation matrix) |

### 💡 Code Snippet

```python
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

Xs = StandardScaler().fit_transform(X)   # ALWAYS scale first!
pca = PCA(n_components=0.95)             # keep 95% variance
Z = pca.fit_transform(Xs)
print(pca.explained_variance_ratio_)
print(np.cumsum(pca.explained_variance_ratio_))
```

---

## 7.6 Critical: Always Standardize First

PCA is **distance/variance-based**. If one feature is in dollars (0–1,000,000) and another in years (0–100), the dollar feature dominates. **StandardScaler** (mean 0, std 1) before PCA is mandatory.

---

## 7.7 PCA vs Other Methods

| Method | Type | Use |
|--------|------|-----|
| **PCA** | Linear, unsupervised | Max variance, visualization, pre-processing |
| **t-SNE** | Non-linear | Visualization only (local structure) |
| **UMAP** | Non-linear | Visualization, faster than t-SNE |
| **LDA** | Linear, **supervised** | Max class separation |

---

## 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "PCA linear or non-linear?" | Linear (rotates axes via eigendecomposition) |
| "Why scale?" | Variance-scale features dominate components otherwise |
| "PC1 meaning?" | Direction of maximum variance (largest eigenvalue) |
| "PCA for classification?" | No — unsupervised; use LDA if labels matter |
| "Limitations?" | Assumes linear, sensitive to outliers, components hard to interpret |

---

## 🎯 Practice Problems

1. Covariance matrix $\begin{bmatrix}4&0\\0&1\end{bmatrix}$. Eigenvalues?
   - *Answer*: 4 and 1 (diagonal → eigenvalues on diagonal). PC1 explains 4/5 = 80%.

2. Why can't you use PCA to reduce a categorical-heavy dataset naively?
   - *Answer*: PCA assumes continuous, standardized numeric; categories need encoding first; non-linear structure lost.

3. 10 components, eigenvalues sum=10, top 3 sum=7. Variance kept by top 3?
   - *Answer*: 70%.

---

*Next: **Chapter 8: Neural Networks & Deep Learning** — Neurons, Activation, Gradient Descent, Backpropagation, Loss Functions.*