# Chapter 15: XGBoost — Deep Dive

> "XGBoost is gradient boosting done with mathematical rigor and engineering obsession." — Adapted

This is an interview-ready deep dive on **XGBoost**, the model Chethan used at Mobileum for telecom-scale fraud detection (XGBoost on SIP-layer metadata, 18% accuracy lift). By the end you can both *train* it and *explain every part* of it.

---

## 15.1 Intuition First — Fix the Mistakes, Round by Round

**Ensembles** combine weak learners. Two flavors:
- **Bagging** (Random Forest): build many independent trees on random bootstrap samples, then vote. Reduces **variance**.
- **Boosting**: build trees **one at a time**, each new tree trained to correct the errors of the model *so far*. Reduces **bias** (and variance via averaging).

### 🔄 Visual: Bagging vs Boosting

```mermaid
flowchart TD
    subgraph BAG["BAGGING (parallel)"]
        B0["Bootstrap 1"] --> T1["Tree 1"]
        B1["Bootstrap 2"] --> T2["Tree 2"]
        Bn["Bootstrap B"] --> Tn["Tree B"]
        T1 --> V["Vote / Average"]
        T2 --> V
        Tn --> V
    end
    subgraph BOOST["BOOSTING (sequential)"]
        I["Start: F0 = mean"] --> R1["Tree fits residuals of F0"]
        R1 --> U1["F1 = F0 + eta*Tree1"]
        U1 --> R2["Tree fits residuals of F1"]
        R2 --> U2["F2 = F1 + eta*Tree2"]
        U2 --> RN["... M rounds"]
        RN --> OUT["F_M = final model"]
    end
    style BAG fill:#eef,stroke:#88a
    style BOOST fill:#fee,stroke:#a88
```

**XGBoost = "Extreme Gradient Boosting"**: the same boosting idea, but with (1) **second-order** Taylor expansion (uses gradient *and* Hessian), (2) an explicit **regularization term** on trees, (3) **pruning by gain**, and (4) serious **engineering** (parallel tree building, cache-aware, sparse/missing handling).

---

## 15.2 The Objective Function

XGBoost minimizes a regularized loss:

\[
\mathcal{O} = \sum_{i=1}^n L(y_i, \hat{y}_i) + \sum_{k=1}^K \Omega(f_k)
\]

The regularization on tree \(f_k\) is:

\[
\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2
\]

- \(T\) = number of leaf nodes.
- \(w_j\) = leaf weight (the score assigned to leaf \(j\)).
- \(\gamma\) = minimum loss reduction to split (complexity control; prunes).
- \(\lambda\) = L2 penalty on leaf weights (shrinks them → less overfit).
- (There is also an L1 option \(\alpha \sum |w_j|\).)

**In words**: the first term fits the data; the second term *penalizes complex trees*, so XGBoost only grows a branch if it genuinely helps.

---

## 15.3 Why Second-Order (Gradient + Hessian)

Classic GBM fits each tree to the **negative gradient** (the residual). XGBoost goes further: it approximates the loss with a **second-order Taylor expansion** around the current model, using both the gradient \(g_i\) and the Hessian \(h_i = \frac{\partial^2 L}{\partial \hat{y}^2}\).

For a single new tree \(f\), the objective (ignoring constants) becomes:

\[
\tilde{\mathcal{O}}^{(t)} \approx \sum_{i=1}^n \left[ g_i f(x_i) + \frac{1}{2} h_i f(x_i)^2 \right] + \Omega(f)
\]

Grouping by leaf \(j\) (where \(I_j\) = indices in leaf \(j\), and \(w_j\) = its weight):

\[
\tilde{\mathcal{O}}^{(t)} = \sum_{j=1}^T \left[ \left(\sum_{i\in I_j} g_i\right) w_j + \frac{1}{2}\left(\sum_{i\in I_j} h_i + \lambda\right) w_j^2 \right] + \gamma T
\]

This is a quadratic in \(w_j\), minimized at:

\[
w_j^* = -\frac{\sum_{i\in I_j} g_i}{\sum_{i\in I_j} h_i + \lambda}
\]

Plugging \(w_j^*\) back gives the **quality score of a leaf** (the "Gain" numerator). The Hessian makes the step size *adaptive* — flat regions (large \(h\)) shrink the leaf weight automatically.

---

## 15.4 The Split-Gain Formula (The Interview Core)

When considering a candidate split that divides node \(I\) into left \(L\) and right \(R\), XGBoost computes:

\[
\text{Gain} = \frac{1}{2}\left[
\frac{(\sum_{i\in L} g_i)^2}{\sum_{i\in L} h_i + \lambda}
+
\frac{(\sum_{i\in R} g_i)^2}{\sum_{i\in R} h_i + \lambda}
-
\frac{(\sum_{i\in I} g_i)^2}{\sum_{i\in I} h_i + \lambda}
\right] - \gamma
\]

- The bracket = improvement in the objective from splitting.
- \(-\gamma\) = penalty for adding a leaf.
- **If Gain < 0 → do NOT split** (pruned). This is how XGBoost controls overfitting structurally.

### 🔄 Visual: how XGBoost builds one tree

```mermaid
flowchart TD
    N["Node with instances"] --> G["Compute g, h per instance"]
    G --> C["For each feature/threshold:\ncompute Gain"]
    C --> B{"Best Gain > 0?"}
    B -->|Yes| SP["Split into L / R"]
    B -->|No| LEAF["Make it a leaf\nw* = -G/(H+lambda)"]
    SP --> G
    style C fill:#efe,stroke:#8a8
    style LEAF fill:#eef,stroke:#88a
```

---

## 15.5 Dry Run — Compute a Split's Gain

Suppose at a node we have 4 instances with:
- gradients \(g = [-2, -1, 1, 2]\)
- hessians \(h = [1, 1, 1, 1]\)

Consider a split: **Left = {pt1, pt2}**, **Right = {pt3, pt4}**.

Parent (I): \(\sum g = 0\), \(\sum h = 4\).

Left (L): \(\sum g = -3\), \(\sum h = 2\).
Right (R): \(\sum g = 3\), \(\sum h = 2\).

Set \(\lambda = 0\), \(\gamma = 0.5\).

\[
\text{Gain} = \frac{1}{2}\left[
\frac{(-3)^2}{2+0} + \frac{3^2}{2+0} - \frac{0^2}{4+0}
\right] - 0.5
= \frac{1}{2}\left[ \frac{9}{2} + \frac{9}{2} - 0 \right] - 0.5
= \frac{1}{2}[9] - 0.5 = 4.5 - 0.5 = 4.0
\]

**Gain = 4.0 > 0 → split is worthwhile.** (If \(\gamma\) were, say, 5, Gain would be \(-1\) → prune, no split.)

Leaf weights after split:
\[
w_L^* = -\frac{-3}{2+0} = 1.5, \quad
w_R^* = -\frac{3}{2+0} = -1.5
\]

---

## 15.6 The Additive Training Algorithm

1. Initialize \(F_0 = \arg\min_\gamma \sum L(y_i, \gamma)\) (e.g., the mean for MSE).
2. For \(m = 1\) to \(M\):
   a. Compute gradients \(g_i = \partial L/\partial \hat{y}_i\) and hessians \(h_i\) at current \(F_{m-1}\).
   b. Fit a shallow tree \(f_m\) to the "pseudo-residuals" using the Gain formula; find leaf weights \(w_j^*\).
   c. **Line search / learning rate**: choose step \(\eta\) (or optimal \(\rho_m\)), update
      \[
      F_m = F_{m-1} + \eta \cdot f_m
      \]
3. Return \(F_M\).

\(\eta\) (a.k.a. `eta`) is **shrinkage**: small \(\eta\) (e.g., 0.1) makes many small careful steps → better generalization.

---

## 15.7 Python — xgboost in Practice

```python
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y)

dtrain = xgb.DMatrix(X_tr, label=y_tr)
dval   = xgb.DMatrix(X_val, label=y_val)

params = {
    "objective": "binary:logistic",
    "eval_metric": "auc",
    "max_depth": 6,
    "eta": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "lambda": 1.0,
    "alpha": 0.0,
    "gamma": 0.0,
}

bst = xgb.train(
    params, dtrain,
    num_boost_round=200,
    evals=[(dval, "val")],
    early_stopping_rounds=20,
)
print("best AUC:", bst.best_score)
pred = bst.predict(dval, iteration_range=(0, bst.best_iteration + 1))
```

**Note**: `early_stopping_rounds` picks the round with best validation score — essential to avoid overfitting.

---

## 15.8 Hyperparameters (Memorize the Levers)

| Param | Meaning | Too low | Too high |
|-------|---------|---------|----------|
| `eta` | Learning rate (shrinkage) | Slow, may underfit | Fast, overfit |
| `max_depth` | Tree depth | Underfit | Overfit, slow |
| `min_child_weight` | Min Hessian sum in a leaf | Overfit | Underfit |
| `subsample` | Row sampling per tree | Slower, less data | Overfit if ≈1 |
| `colsample_bytree` | Feature sampling per tree | Less signal | Overfit if ≈1 |
| `lambda` | L2 on leaf weights | Overfit | Underfit |
| `alpha` | L1 on leaf weights | Overfit | Underfit (sparser) |
| `gamma` | Min split loss reduction | Overfit | Underfit (pruned) |

### 🔄 Visual: regularization levers map to stages

```mermaid
flowchart LR
    A["eta: step size"] --> S["Shrink updates"]
    B["subsample / colsample"] --> S2["Add randomness -> less overfit"]
    C["lambda / alpha"] --> S3["Shrink leaf weights"]
    D["gamma / min_child_weight"] --> S4["Prune splits"]
    S --> M["Generalization"]
    S2 --> M
    S3 --> M
    S4 --> M
    style M fill:#efe,stroke:#8a8
```

---

## 15.9 Handling Missing Values

XGBoost learns, **at each node**, a **default direction** for missing values: it tries sending missings left and right during training and picks the direction with better Gain. At inference, a missing value automatically follows that learned default. No imputation needed.

---

## 15.10 Why It Is Fast (Engineering)

- **Exact + approximate histogram splitting**: bins features into histograms; finds splits on bins (fast).
- **Column blocks / cache-aware**: pre-sorts each feature once, reuses across nodes.
- **Parallel tree construction**: splits across features/columns.
- **Out-of-core**: compresses and streams data when it doesn't fit RAM.
- **Sparse-aware**: missing values handled natively (above).

---

## 15.11 XGBoost vs LightGBM vs Random Forest vs GBM

| | Growth | Order | Missing | Speed | Overfit control |
|---|--------|-------|---------|-------|-----------------|
| **Random Forest** | — | Bagging (parallel) | Impute needed | Med | Bagging variance reduction |
| **GBM (classic)** | Level-wise | Boosting | Manual impute | Slow (serial) | Shrinkage only |
| **XGBoost** | Level-wise (balanced) | Boosting | Learned default | Fast | Gain+γ+λ+α+subsample |
| **LightGBM** | **Leaf-wise** (deepest gain) | Boosting | Learned default | Very fast | `num_leaves`, `min_data_in_leaf` |

**Leaf-wise vs level-wise**: LightGBM grows the leaf with the biggest gain (can go deep on one side → faster, but needs `min_data_in_leaf` to avoid overfitting). XGBoost grows all leaves at a level evenly.

---

## 15.12 The Gojek / Mobileum Context — Fraud Detection at Scale

At Mobileum, Chethan built an **XGBoost-based fraud detection system using SIP-layer metadata**, deployed in **both batch and real-time pipelines** at telecom scale. Key points:

- **Features**: 50+ domain features enriched with IP geolocation and ASN data.
- **Accuracy lift**: **+18%** via permutation importance + correlation pruning (removed redundant/leaky features).
- **Serving**: same model scores batches (nightly) and real-time (per-call) — XGBoost's fast inference suits both.

### 🔄 Visual: the fraud pipeline

```mermaid
flowchart TD
    RAW["SIP-layer call records"] --> FE["Feature engineering\n50+ feat + IP/ASN"]
    FE --> PR["Prune: permutation importance\n+ correlation drop"]
    PR --> TR["Train XGBoost\n(obj=binary, auc)"]
    TR --> B["Batch scoring (nightly)"]
    TR --> R["Real-time scoring (per call)"]
    B --> OUT["Fraud flags + analyst queue"]
    R --> OUT
    style TR fill:#efe,stroke:#8a8
```

What interviewers probe:

| Question | Answer |
|----------|--------|
| "Why XGBoost over RF?" | Boosting reaches lower bias; XGBoost regularizes structurally; faster inference for real-time. |
| "Class imbalance?" | Fraud << 1% → use `scale_pos_weight`, PR-AUC, recall-focused threshold. |
| "Real-time serving?" | DMatrix-free `predict` on a single row; sub-ms with a small `max_depth`. |
| "How did you get +18%?" | Permutation importance removed leaky/redundant features; correlation pruning cut noise. |

---

## 15.13 Interview Script — Say This Out Loud

> "XGBoost is gradient boosting with a regularized objective: it minimizes the loss plus a penalty on tree complexity — γ per leaf and λ on leaf weights. Unlike classic GBM, which only uses first derivatives, XGBoost uses a second-order Taylor expansion, so each split's Gain uses both gradient and Hessian, making the step size adaptive. It only splits when Gain minus γ is positive, which prunes useless branches. I used it at Mobileum for telecom fraud detection on SIP metadata — 50+ features enriched with IP/ASN — and got an 18% accuracy lift by pruning with permutation importance and correlation. It handles missing values by learning a default direction per node, and serves both batch and real-time because inference is fast."

### 🔑 Follow-up Q&A

| Follow-up | Crisp answer |
|-----------|--------------|
| "What is γ?" | Min loss reduction to split; higher γ → more conservative/pruned trees. |
| "Gradient vs Hessian?" | Gradient = direction of improvement; Hessian = curvature → adaptive step. |
| "How does it handle missing?" | Learns default left/right direction per node at train time. |
| "GBM vs XGBoost?" | XGBoost: 2nd order, regularization, pruning, missing handling, speed. |
| "Leaf-wise vs level-wise?" | LightGBM leaf-wise (fast, deeper) vs XGBoost level-wise (balanced). |
| "Monotonic constraints?" | `monotone_constraints` forces a feature's effect monotone (e.g., discount↑ ⇒ prob↑). |

---

## 15.14 Practice Problems

1. **Gain sign**: Parent \(\sum g=0, \sum h=4\). Split L: \(\sum g=-2,\sum h=2\); R: \(\sum g=2,\sum h=2\). λ=0, γ=0.5. Split?
   - *Answer*: Gain = ½[(4/2)+(4/2)−0] − 0.5 = ½[4] − 0.5 = 2 − 0.5 = 1.5 > 0 → split.

2. **Leaf weight**: Node with \(\sum g = -6, \sum h = 3, \lambda=1\). \(w^*\)?
   - *Answer*: \(w^* = -(-6)/(3+1) = 6/4 = 1.5\).

3. **Why early stopping?** Training AUC keeps rising but val AUC falls.
   - *Answer*: Overfitting; stop at best val round (use `early_stopping_rounds`).

---

*This completes the deep-dive pair: **Isotonic (Ch 14)** for monotonic 1-D response, **XGBoost (Ch 15)** for scalable gradient-boosted trees.*
