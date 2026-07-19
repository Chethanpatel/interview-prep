# Chapter 5: Ensemble Methods — Many Weak Learners, One Strong Model

> "Unity is strength... when there is teamwork and collaboration, wonderful things can be achieved." — Mattie Stepanek

A single model errs in its own way. Combine many models and their errors cancel out. This chapter covers Bagging vs Boosting, Random Forest, XGBoost, and LightGBM.

---

## 5.1 The Big Picture: Bagging vs. Boosting

### 🎯 Intuition First

Imagine a hiring committee deciding on a candidate.

- **Bagging (Bootstrap Aggregating)**: You ask 100 independent interviewers to each decide alone, then take a **vote**. Each interviewer saw a different random sample of the candidate's portfolio. They're diverse → errors average out. (Parallel, independent.)

- **Boosting**: You ask 1 interviewer, see their mistake, then ask the next interviewer to **focus specifically on the cases the first got wrong**, and so on. Each new interviewer fixes the previous gaps. Final decision = weighted combination of all. (Sequential, corrective.)

### 📐 Formal Distinction

| Aspect | **Bagging** | **Boosting** |
|--------|-------------|--------------|
| Training | Parallel (independent) | Sequential (depends on prior) |
| Sampling | Bootstrap (random rows w/ replacement) | Weight misclassified higher each round |
| Goal | Reduce **variance** | Reduce **bias** (and variance) |
| Combines via | Average (reg) / Majority vote (cls) | Weighted sum of weak learners |
| Overfit risk | Low | Higher (needs regularization) |
| Examples | Random Forest, Bagged Trees | AdaBoost, **GBM, XGBoost, LightGBM** |

**Mnemonic**: **Bag** = **B**ootstrap **A**ggregat**g** (parallel, variance). **Boost** = build up sequentially (bias).

### 🔄 Visual: Bagging vs Boosting (how they actually run)

```mermaid
flowchart TD
    subgraph BAG["BAGGING — parallel"]
        B0["Bootstrap sample 1"] --> BT1["Train Tree 1"]
        B1["Bootstrap sample 2"] --> BT2["Train Tree 2"]
        Bn["Bootstrap sample B"] --> BTn["Train Tree B"]
        BT1 --> BV["Average / Majority Vote"]
        BT2 --> BV
        BTn --> BV
    end
    subgraph BOOST["BOOSTING — sequential"]
        I["Start: F0 = mean"] --> R1["Fit tree to residuals of F0"]
        R1 --> U1["F1 = F0 + eta * Tree1"]
        U1 --> R2["Fit tree to residuals of F1"]
        R2 --> U2["F2 = F1 + eta * Tree2"]
        U2 --> RN["... repeat M rounds"]
        RN --> OUT["F_M = final ensemble"]
    end
    style BAG fill:#eef,stroke:#88a
    style BOOST fill:#fee,stroke:#a88
```

**Read it as**: Bagging builds all trees independently and votes. Boosting builds one tree at a time, each one fixing the errors of the combined model so far.

---

## 5.2 Random Forest — Bagging with Trees

### 🎯 Intuition First

Plant many decision trees, each trained on a **random bootstrap sample** of rows AND a **random subset of features** at each split. Then let them vote. The randomness (two sources) decorrelates trees so the average is more stable than any single tree.

### 📐 Formal Definition

For $B$ trees, each tree $T_b$ trained on bootstrap sample $\mathcal{D}_b$ with random feature subsampling:

$$\hat{f}_{RF}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^B T_b(\mathbf{x}) \quad \text{(regression)}$$

$$\hat{f}_{RF}(\mathbf{x}) = \text{majority}\{T_b(\mathbf{x})\}_{b=1}^B \quad \text{(classification)}$$

### 🔑 Out-of-Bag (OOB) Error

Each bootstrap sample leaves ~37% of rows unused (out-of-bag). These serve as a **free validation set** without splitting:

$$OOB\_error = \text{error on points not used to train each tree}$$

### 🔑 Key Hyperparameters

| Param | Effect |
|-------|--------|
| `n_estimators` | More trees = more stable (diminishing returns) |
| `max_features` | `sqrt` (cls) / `1/3` (reg) typical; controls decorrelation |
| `max_depth` | Usually deeper than single tree is fine |

### 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "Why random features?" | Decorrelates trees → averaging independent-ish errors reduces variance more |
| "RF over a single tree?" | Far lower variance, robust, gives feature importance |
| "OOB used for?" | Free CV-like estimate, no separate validation split needed |

---

## 5.3 Gradient Boosting — The Math of "Fix the Mistakes"

### 🎯 Intuition First

Start with a single prediction (e.g., the **average**). Compute residuals (actual − prediction). Train a small tree to **predict the residuals**. Add a fraction of that tree's correction. Repeat. Each step nudges the model toward the truth.

### 📐 Formal Definition (Gradient Boosting Machine)

We minimize loss $L(y, F(\mathbf{x}))$ by additive stagewise expansion:

$$F_m(\mathbf{x}) = F_{m-1}(\mathbf{x}) + \eta \cdot h_m(\mathbf{x})$$

where $h_m$ is a weak learner (shallow tree) fit to the **negative gradient** (pseudo-residuals):

$$r_{im} = -\left[\frac{\partial L(y_i, F(\mathbf{x}_i))}{\partial F(\mathbf{x}_i)}\right]_{F = F_{m-1}}$$

- $\eta$ = learning rate (shrinkage)
- For squared loss: residual $r_{im} = y_i - F_{m-1}(\mathbf{x}_i)$ (ordinary residual)
- For logistic loss: residual = $y_i - p_i$

### 🔑 GBM Algorithm (Step by Step)

1. Initialize $F_0 = \arg\min_\gamma \sum L(y_i, \gamma)$ (e.g., mean for MSE).
2. For $m = 1$ to $M$:
   - Compute residuals $r_{im}$.
   - Fit tree $h_m$ to residuals.
   - Compute optimal step $\rho_m$ (line search) or use $\eta$.
   - Update $F_m = F_{m-1} + \eta h_m$.
3. Return $F_M$.

### 🎯 Dry Run (Regression, MSE, 3 rounds)

Data: actuals $y = [10, 20, 30]$.

**Round 0**: $F_0 = \text{mean} = 20$. Preds = [20,20,20]. Residuals = [-10, 0, +10].

**Round 1**: Train tiny tree on residuals [-10,0,+10]. Suppose tree splits: leaf1 predicts -10 (for first pt), leaf2 predicts +5 (avg of 0,10).  
$F_1 = 20 + 0.1 \times \text{tree}$ (η=0.1): preds = [20-1, 20+0.5, 20+0.5] = [19, 20.5, 20.5].  
New residuals = [-9, -0.5, +9.5].

**Round 2**: Tree fits new residuals. Add 0.1×. Preds move closer to [10,20,30].

… after many rounds → converges near actuals.

**Key insight**: Each tree learns the *error* of the ensemble so far.

---

## 5.4 XGBoost — Extreme Gradient Boosting (Your Gojek Work)

### 🎯 Intuition First

XGBoost is GBM on steroids: it adds **regularization** (to stop overfitting), does **second-order Taylor approximation** (uses both gradient AND hessian), and is engineered for **speed** (parallel, cache-aware, sparse-aware).

### 📐 Formal Objective

XGBoost minimizes:

$$\mathcal{O} = \sum_{i=1}^n L(y_i, \hat{y}_i) + \sum_{k=1}^K \Omega(f_k)$$

where the regularization term for tree $f_k$ is:

$$\Omega(f) = \gamma T + \frac{1}{2}\lambda \sum_{j=1}^T w_j^2$$

- $T$ = number of leaf nodes
- $w_j$ = leaf weight (score)
- $\gamma$ = min loss reduction to split (complexity control)
- $\lambda$ = L2 penalty on leaf weights

### 🔑 The Split-Gain Formula (Interview Core)

For a candidate split, XGBoost computes the gain using **gradients ($g$) and hessians ($h$)**:

$$Gain = \frac{1}{2}\left[ \frac{(\sum_{i\in L} g_i)^2}{\sum_{i\in L} h_i + \lambda} + \frac{(\sum_{i\in R} g_i)^2}{\sum_{i\in R} h_i + \lambda} - \frac{(\sum_{i\in I} g_i)^2}{\sum_{i\in I} h_i + \lambda} \right] - \gamma$$

- Left ($L$) and Right ($R$) are child node gradients/hessians; $I$ is the parent.
- **If Gain < 0 (after −γ)** → don't split (pruned).

This is why XGBoost controls overfitting so well — it only splits when the gain outweighs the complexity cost $\gamma$.

### 🔑 Exact Tree-Building Dry Run

Suppose at a node we have 4 training points with gradients $g = [-2, -1, 1, 2]$ (residual directions) and hessians $h = [1,1,1,1]$.

Consider split: Left = {pt1, pt2}, Right = {pt3, pt4}.

- Parent: $\sum g = 0$, $\sum h = 4$. Term = $0^2/(4+\lambda)=0$.
- Left: $\sum g = -3$, $\sum h = 2$. Term = $(-3)^2/(2+\lambda) = 9/(2+\lambda)$.
- Right: $\sum g = 3$, $\sum h = 2$. Term = $9/(2+\lambda)$.

$Gain = \frac{1}{2}[9/(2+\lambda) + 9/(2+\lambda) - 0] - \gamma = 9/(2+\lambda) - \gamma$.

If $\lambda=1, \gamma=1$: Gain = $9/3 - 1 = 3 - 1 = 2 > 0$ → **split is worthwhile**.

### 🔑 Key Hyperparameters (Memorize)

| Param | Meaning | Typical |
|-------|---------|---------|
| `eta` (learning_rate) | Shrinkage per round | 0.01–0.3 |
| `max_depth` | Tree depth | 3–10 |
| `min_child_weight` | Min hessian sum in leaf | controls overfit |
| `subsample` | Row sampling | 0.5–1.0 |
| `colsample_bytree` | Feature sampling | 0.5–1.0 |
| `lambda` / `alpha` | L2 / L1 reg | tune |
| `gamma` | Min split loss | higher = more conservative |

### 💡 Code Snippet

```python
import xgboost as xgb
from sklearn.model_selection import train_test_split

X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2)
dtrain = xgb.DMatrix(X_tr, label=y_tr)
dval   = xgb.DMatrix(X_val, label=y_val)

params = {
    'objective': 'binary:logistic',
    'max_depth': 6,
    'eta': 0.1,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'eval_metric': 'auc'
}
bst = xgb.train(params, dtrain, num_boost_round=200,
                evals=[(dval, 'val')], early_stopping_rounds=20)
```

### 🎯 Interview Cheatsheet (XGBoost)

| Question | Answer |
|----------|--------|
| "XGBoost vs GBM?" | 2nd-order Taylor (uses hessian), regularization term, built-in pruning, engineered speed |
| "How does it handle missing values?" | Learns default direction at each split (sparse-aware) |
| "Why so fast?" | Parallel tree construction, cache blocking, out-of-core compute |
| "Overfitting control?" | η, subsample, colsample, λ, α, γ, early stopping |
| "Your Gojek use?" | XGBoost fraud detection on SIP metadata, 18% accuracy lift via feature pruning |

---

## 5.5 LightGBM — Leaf-Wise Growth

### 🎯 Intuition First

XGBoost grows trees **level-wise** (symmetric, all leaves at same depth). LightGBM grows **leaf-wise** — it always splits the **leaf with the biggest loss reduction**, going deeper on one side. Faster and often more accurate on large data, but needs smaller `num_leaves` / `min_data_in_leaf` to avoid overfit.

### 📐 Formal Distinction

| Feature | XGBoost | LightGBM |
|---------|---------|----------|
| Growth | Level-wise (balanced) | Leaf-wise (deepest gain) |
| Histogram | Yes | Yes (faster, GOSS) |
| Categorical | Needs encoding | Native categorical support |
| Exclusive Features | — | **EFB** (bundles sparse features) |
| Speed | Fast | Faster on large data |

**GOSS** (Gradient-based One-Side Sampling): keeps high-gradient (hard) instances, samples low-gradient → speeds up without losing much info.

### 🔑 Key Hyperparameters

| Param | Meaning |
|-------|---------|
| `num_leaves` | Max leaves per tree (NOT depth!) — main complexity knob |
| `min_data_in_leaf` | Prevents overfit on leaf-wise |
| `feature_fraction` | Feature subsample |
| `bagging_fraction` / `bagging_freq` | Row subsample |

### 💡 Code Snippet

```python
import lightgbm as lgb

train_data = lgb.Dataset(X_tr, label=y_tr)
params = {
    'objective': 'binary',
    'metric': 'auc',
    'num_leaves': 31,
    'learning_rate': 0.05,
    'feature_fraction': 0.9
}
bst = lgb.train(params, train_data, num_boost_round=200,
                valid_sets=[lgb.Dataset(X_val, label=y_val)],
                callbacks=[lgb.early_stopping(20)])
```

### 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "Leaf-wise danger?" | Can overfit deep narrow leaves → use min_data_in_leaf, smaller num_leaves |
| "LightGBM vs XGBoost speed?" | Histogram + GOSS + EFB → often 10× faster on big data |
| "When prefer which?" | LightGBM for large tabular; XGBoost battle-tested, great defaults |

---

## 5.6 Worked Comparison Table

| Model | Bias | Variance | Speed | Interpretability | Best for |
|-------|------|----------|-------|------------------|----------|
| Single Tree | High | High | Fast | High | Baselines |
| Random Forest | Med | **Low** | Med | Med (imp.) | General, robust |
| XGBoost | **Low** | Low-Med | Fast | Low-Med | Competitions, tabular |
| LightGBM | **Low** | Low-Med | **Very Fast** | Low-Med | Large tabular |

---

## 🎯 Practice Problems

1. **Bagging vs Boosting**: Which reduces variance, which bias?
   - *Answer*: Bagging → variance; Boosting → bias (also helps variance via averaging).

2. **XGBoost gain**: Parent $\sum g=0, \sum h=4$. Split → L: $\sum g=-2,\sum h=2$; R: $\sum g=2,\sum h=2$. λ=0, γ=0.5. Split?
   - *Answer*: Gain = 0.5[(4/2)+(4/2)-0] - 0.5 = 0.5[2+2]-0.5 = 2-0.5 = 1.5 > 0 → split.

3. **LightGBM**: Why set `num_leaves` carefully?
   - *Answer*: Leaf-wise growth → too many leaves = overfit; cap with min_data_in_leaf.

---

*Next: **Chapter 6: Model Evaluation & Metrics** (Confusion Matrix, Precision, Recall, ROC-AUC, TPR/FPR, Bias-Variance Tradeoff).*