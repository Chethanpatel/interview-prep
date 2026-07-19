# Chapter 12: Unsupervised Learning — K-Means Clustering

> "Clustering finds the natural groups hiding in your data — no labels required." — Adapted

So far we predicted labels (supervised). Clustering **discovers** structure when you have no target. K-Means is the most common algorithm.

---

## 12.1 Intuition First

Scatter 1000 dots on a floor. You suspect they form a few groups. K-Means:
1. Pick K random "center" points.
2. Assign every dot to its **nearest center**.
3. Move each center to the **average** of its assigned dots.
4. Repeat until centers stop moving.

Result: K tight clusters.

---

## 12.2 Formal Definition

### 🔄 Visual: the K-Means loop (Lloyd's algorithm)

```mermaid
flowchart TD
    INIT["Init K centers\n(k-means++ preferred)"] --> A["Assignment step\neach point -> nearest center"]
    A --> U["Update step\nmove center to mean of its points"]
    U --> Q{"Centers stopped moving?"}
    Q -->|No| A
    Q -->|Yes| DONE["Converged clusters"]
    style A fill:#efe,stroke:#8a8
    style U fill:#eef,stroke:#88a
    style DONE fill:#fee,stroke:#a88
```

**Read it as**: assign every point to its closest center, then drag each center to the middle of its points; repeat until nothing moves.

Given $n$ points $\mathbf{x}_i$ and K centers $\boldsymbol{\mu}_k$, K-Means minimizes **within-cluster sum of squares (WCSS)**:

$$J = \sum_{k=1}^K \sum_{\mathbf{x}_i \in C_k} \|\mathbf{x}_i - \boldsymbol{\mu}_k\|^2$$

**Algorithm (Lloyd's)**:
1. Initialize $\boldsymbol{\mu}_1..\boldsymbol{\mu}_K$ (random / k-means++).
2. **Assign**: $C_k = \{\mathbf{x}: \|\mathbf{x}-\boldsymbol{\mu}_k\|^2 \le \|\mathbf{x}-\boldsymbol{\mu}_j\|^2\ \forall j\}$
3. **Update**: $\boldsymbol{\mu}_k = \frac{1}{|C_k|}\sum_{\mathbf{x}\in C_k}\mathbf{x}$
4. Repeat 2–3 until convergence.

---

## 12.3 k-means++ Initialization

Naive random init can give bad/empty clusters. **k-means++** spreads initial centers:
1. First center = random point.
2. Next center = point chosen with probability ∝ squared distance to nearest existing center.
→ Better, more stable clusters.

---

## 12.4 Choosing K — The Elbow Method

| Method | How |
|-------|-----|
| **Elbow** | Plot WCSS vs K; pick the "bend" |
| **Silhouette** | Measure how similar point is to own cluster vs next; maximize avg |

**Silhouette score** for point $i$:
$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$$
- $a(i)$ = avg distance to own cluster
- $b(i)$ = avg distance to nearest other cluster
- Range: −1 (wrong) to 1 (well-clustered).

---

## 12.5 Dry Run (K=2, tiny data)

Points: A(1,1), B(1,2), C(9,8), D(8,9).

Init centers: μ1=(1,1), μ2=(9,8).

**Iter 1 — Assign**:
- A dist to μ1=0 → C1. B dist to μ1=1 → C1. C dist to μ2=0 → C2. D dist μ2=√2 → C2.
- C1={A,B}, C2={C,D}.

**Iter 1 — Update**:
- μ1 = avg(A,B) = (1,1.5). μ2 = avg(C,D) = (8.5,8.5).

**Iter 2 — Assign**: unchanged (A,B near μ1; C,D near μ2). Converged.

Clusters: {(1,1),(1,2)} and {(9,8),(8,9)} ✓.

---

## 12.6 Critical Preprocessing

| Step | Why |
|-----|-----|
| **Standardize** | K-Means uses Euclidean distance; scale matters |
| **Handle outliers** | They drag centers |
| **Dimensionality** | Curse of dimensionality weakens distance meaning |

---

## 12.7 Code Snippet

```python
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

Xs = StandardScaler().fit_transform(X)
km = KMeans(n_clusters=3, init='k-means++', n_init=10, random_state=42)
labels = km.fit_predict(Xs)
print(silhouette_score(Xs, labels))
print(km.inertia_)   # WCSS
```

---

## 12.8 K-Means vs Alternatives

| Algorithm | Best for |
|-----------|----------|
| **K-Means** | Spherical, similar-size clusters |
| **DBSCAN** | Arbitrary shapes, noise/outliers |
| **Hierarchical** | Small data, dendrograms |
| **GMM** | Overlapping, probabilistic clusters |

---

## 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "Assumption?" | Clusters are spherical, similar variance, similar size |
| "How many K?" | Elbow / Silhouette |
| "Sensitive to?" | Init, scale, outliers, K |
| "K-Means vs PCA?" | PCA reduces dims (unsupervised); K-Means groups |

---

## 🎯 Practice

1. K-Means on [0,0],[0,1],[10,10],[10,11], K=2. Clusters?
   - *Answer*: {(0,0),(0,1)} and {(10,10),(10,11)}.

2. Why standardize before K-Means?
   - *Answer*: Euclidean distance dominated by large-scale features otherwise.

3. Silhouette = −0.1 means?
   - *Answer*: Points likely assigned to wrong clusters.

---

*Next: **Chapter 13: Optimization with PuLP (MILP)** — your Gojek discount-allocation use case.*