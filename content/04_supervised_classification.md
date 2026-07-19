# Chapter 4: Supervised Learning — Classification

> "The purpose of classification is to assign items to their proper categories." — Unknown

Classification predicts a **category** (spam/not-spam, fraud/legit, cat/dog). This chapter covers Logistic Regression, Decision Trees, and KNN.

---

## 4.1 Logistic Regression — Probability of a Class

### 🎯 Intuition First

Linear regression gives any number ($-100$ to $1000$). But probability must be between **0 and 1**. Logistic regression wraps a linear equation inside the **sigmoid** function that squashes any real number into (0,1).

### 📐 Formal Definition

Linear part: $z = \beta_0 + \beta_1 x_1 + ... + \beta_p x_p$

Sigmoid (logistic) function:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

**Predicted probability**:

$$P(y=1 | \mathbf{x}) = \frac{1}{1 + e^{-(\beta_0 + \boldsymbol{\beta}^T \mathbf{x})}}$$

Decision boundary at 0.5 → classify as 1 when $z > 0$.

### 🔑 Log-Odds (The "Logit")

$$\text{logit}(p) = \ln\left(\frac{p}{1-p}\right) = \beta_0 + \boldsymbol{\beta}^T \mathbf{x}$$

- **Odds** = $p/(1-p)$. Odds of 4 means 4:1 in favor.
- Coefficient $\beta_j$: a 1-unit increase in $x_j$ multiplies the **odds** by $e^{\beta_j}$ (holding others constant).

### 🔑 Training — Maximum Likelihood

We **cannot** use OLS (outputs aren't 0/1). Instead maximize the **likelihood** of observed labels:

$$\mathcal{L}(\boldsymbol{\beta}) = \prod_{i=1}^n P(y_i|\mathbf{x}_i)^{y_i} (1-P(y_i|\mathbf{x}_i))^{1-y_i}$$

Equivalent: minimize **Negative Log-Likelihood (Cross-Entropy)**:

$$J(\boldsymbol{\beta}) = -\sum_{i=1}^n \left[ y_i \ln(\hat{p}_i) + (1-y_i)\ln(1-\hat{p}_i) \right]$$

Optimized with **Gradient Descent** (see Chapter 8).

### 🎯 Dry Run Example

Suppose trained model: $P(fraud) = \sigma(-3 + 2 \cdot \text{amount1000} + 1 \cdot \text{intl})$.

Transaction: amount=\$2000 (so amount1000=2), intl=1.

$z = -3 + 2(2) + 1 = -3 + 4 + 1 = 2$

$P = \sigma(2) = 1/(1+e^{-2}) = 1/(1+0.135) = 0.88$

→ **88% fraud probability** → flag as fraud.

### 💡 Code Snippet

```python
from sklearn.linear_model import LogisticRegression
import numpy as np

X = np.array([[1,0],[2,1],[3,0],[1,1],[2,0]])
y = np.array([0,1,1,0,1])

clf = LogisticRegression().fit(X, y)
print(clf.predict_proba([[2,1]]))   # probabilities
print(np.exp(clf.coef_))            # odds ratios
```

### 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "Linear vs Logistic regression?" | Linear predicts a number; Logistic predicts a probability (via sigmoid). |
| "Why not MSE for logistic?" | MSE not convex for logistic; cross-entropy gives nice gradients. |
| "Interpret coefficient?" | $e^{\beta_j}$ = odds multiplier per unit change. |
| "When to use?" | Linearly separable-ish problems, need calibrated probabilities. |

---

### 🔄 Visual: picking a classification model

```mermaid
flowchart TD
    Q1{"Need calibrated\nprobabilities?"} -->|Yes| Q2{"Linearly separable\n-ish?"}
    Q1 -->|No, complex boundaries| RF["Random Forest / XGBoost"]
    Q2 -->|Yes| LOG["Logistic Regression"]
    Q2 -->|No| DT["Decision Tree / Tree ensemble"]
    Q1 -->|Small data, interpret| KNN["KNN\n(after scaling)"]
    style LOG fill:#eef,stroke:#88a
    style RF fill:#efe,stroke:#8a8
```

**Read it as**: want probabilities + simple? logistic. want accuracy + non-linear? trees/ensembles. tiny interpretable? KNN or a single tree.

## 4.2 Decision Trees — Ask Questions, Split Data

### 🎯 Intuition First

You want to classify an animal. You ask: "Does it have feathers?" If yes → bird; if no → ask "Does it live in water?" … A decision tree is exactly this: a series of **yes/no questions** that split data into purer groups.

### 📐 Formal Definition

A tree partitions feature space into **rectangular regions**. At each node we choose the feature + threshold that **best separates** classes.

**Splitting criteria** (classification):

| Criterion | Formula (for node with classes) | Minimizes |
|-----------|--------------------------------|-----------|
| **Gini Impurity** | $G = 1 - \sum_{k} p_k^2$ | Probability of misclassifying a random item |
| **Entropy / Information Gain** | $H = -\sum p_k \log_2 p_k$ | Uncertainty; gain = parent $H$ − weighted child $H$ |

Lower Gini / Entropy = **purer** node.

### 🔑 How a Split Is Chosen (Dry Run)

Parent node: [4 red, 4 blue] → Gini = $1 - (0.5^2 + 0.5^2) = 0.5$

Split on feature $X < 3$:
- Left child: [3 red, 1 blue] → Gini = $1 - (0.75^2+0.25^2) = 0.375$
- Right child: [1 red, 3 blue] → Gini = $1 - (0.25^2+0.75^2) = 0.375$

Weighted Gini after split = $0.5(0.375) + 0.5(0.375) = 0.375$

**Gini decrease** = $0.5 - 0.375 = 0.125$ → good split.

### 🔑 Hyperparameters

| Param | Effect |
|-------|--------|
| `max_depth` | Deeper = more complex (overfit risk) |
| `min_samples_split` | Min samples to split a node |
| `min_samples_leaf` | Min samples in a leaf |
| `max_features` | Random subset of features per split (also used in RF) |

### 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "Gini vs Entropy?" | Very similar; Gini slightly faster (no log). Both measure impurity. |
| "Overfitting?" | Unbounded depth → memorizes training data. Prune or limit depth. |
| "Pros/cons?" | Pros: interpretable, handles non-linear, no scaling needed. Cons: unstable, high variance. |

---

## 4.3 K-Nearest Neighbors (KNN) — "You Are Your Neighbors"

### 🎯 Intuition First

You move to a new city. To guess if a neighborhood is "good," you look at the 5 closest neighborhoods and take a vote. KNN classifies a point by the **majority label of its k nearest training points**.

### 📐 Formal Definition

Given query $\mathbf{x}$, find the $k$ training points with smallest distance $d(\mathbf{x}, \mathbf{x}_i)$.

**Classification**: $\hat{y} = \text{mode}\{y_i : i \in \mathcal{N}_k(\mathbf{x})\}$

**Regression**: $\hat{y} = \frac{1}{k}\sum_{i \in \mathcal{N}_k} y_i$

Distance usually **Euclidean**: $d(\mathbf{a},\mathbf{b}) = \sqrt{\sum (a_j - b_j)^2}$

### 🔑 Key Properties

| Property | Implication |
|----------|-------------|
| **Lazy learner** | No training step; all computation at prediction (slow inference) |
| **Feature scaling required** | Distances dominated by large-scale features → always StandardScaler |
| **Curse of dimensionality** | In high-D, all points roughly equidistant → KNN degrades |

### 🔑 Choosing k

- Small $k$ (e.g., 1) → low bias, high variance (noisy)
- Large $k$ → smoother, lower variance, higher bias
- Pick $k$ via cross-validation (odd $k$ avoids ties in binary)

### 💡 Code Snippet

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler().fit(X_train)
knn = KNeighborsClassifier(n_neighbors=5).fit(scaler.transform(X_train), y_train)
knn.predict(scaler.transform(X_test))
```

### 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "KNN pros/cons?" | Pros: simple, no training, non-linear. Cons: slow at inference, needs scaling, bad in high-D. |
| "How to pick distance?" | Euclidean default; use Manhattan for grid-like; cosine for text. |
| "KNN for huge data?" | No — inference is $O(n)$ per query. Use trees (KD-tree, Ball-tree) or ANN. |

---

## 🎯 Practice Problems

1. **Logistic**: Model $P=\sigma(1 - 0.5x)$. At $x=2$, what's $P$?
   - *Answer*: $z=1-1=0$, $P=\sigma(0)=0.5$.

2. **Tree split**: Node [5 A, 5 B] (Gini 0.5). Split gives Left [4A,1B], Right [1A,4B]. Weighted Gini?
   - *Answer*: Left Gini=$1-(0.8^2+0.2^2)=0.32$; Right same=0.32; weighted=$0.5(0.32)+0.5(0.32)=0.32$; decrease=0.18.

3. **KNN**: 3-NN at point with neighbors labeled [1,0,1]. Prediction?
   - *Answer*: majority = 1 (two 1s).

---

*Next: **Chapter 5: Ensemble Methods** (Bagging vs Boosting, Random Forest, XGBoost, LightGBM) with dry runs of XGBoost.*