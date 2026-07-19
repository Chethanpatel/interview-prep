# Chapter 6: Model Evaluation & Metrics — Proving Your Model Works

> "Measurement is the first step that leads to control and eventually to improvement." — James Harrington

A model that looks good on training data can be useless. This chapter teaches you to **measure honestly** — classification metrics, ROC-AUC, regression errors, and the bias-variance tradeoff.

---

## 6.1 The Confusion Matrix — Four Outcomes

### 🎯 Intuition First

Your spam filter makes 4 possible mistakes/correct calls. Think of "Positive" = spam, "Negative" = ham.

| | **Predicted: Positive** | **Predicted: Negative** |
|---|---|---|
| **Actual: Positive** | ✅ True Positive (TP) | ❌ False Negative (FN) — missed spam |
| **Actual: Negative** | ❌ False Positive (FP) — good mail flagged | ✅ True Negative (TN) |

- **TP**: Caught the spam. Good.
- **FN**: Spam slipped through. (Type II error)
- **FP**: Innocent mail quarantined. (Type I error)
- **TN**: Correctly left alone. Good.

### 📐 Formal Definitions (Core Rates)

| Metric | Formula | Plain meaning |
|--------|---------|---------------|
| **TPR / Sensitivity / Recall** | $TPR = \frac{TP}{TP+FN}$ | Of all real positives, how many caught |
| **FPR (Fall-out)** | $FPR = \frac{FP}{FP+TN}$ | Of all real negatives, how many falsely flagged |
| **Specificity** | $Spec = \frac{TN}{TN+FP} = 1-FPR$ | Of real negatives, how many correctly cleared |
| **Precision** | $Prec = \frac{TP}{TP+FP}$ | Of things flagged positive, how many truly are |
| **Recall** | = TPR (above) | Same as sensitivity |
| **F1-Score** | $F1 = \frac{2 \cdot Prec \cdot Rec}{Prec + Rec}$ | Harmonic mean — balances P & R |
| **Accuracy** | $\frac{TP+TN}{TP+TN+FP+FN}$ | Overall correct (misleading if imbalanced) |

### 🔑 Sensitivity vs Specificity Mnemonic

- **Sensitivity** answers: *"When disease IS present, will test catch it?"* (TPR)
- **Specificity** answers: *"When disease ABSENT, will test clear it?"* (TNR)

**Trade-off**: Lowering the threshold catches more positives (↑ sensitivity) but flags more negatives too (↑ FPR, ↓ specificity).

### 🎯 Worked Example

Test results: TP=80, FN=20, FP=10, TN=890.

| Metric | Calc | Value |
|--------|------|-------|
| Sensitivity/Recall | 80/(80+20) | 0.80 |
| Specificity | 890/(890+10) | 0.989 |
| Precision | 80/(80+10) | 0.889 |
| F1 | 2·0.889·0.8/(0.889+0.8) | 0.842 |
| Accuracy | (80+890)/1000 | 0.97 |
| FPR | 10/(10+890) | 0.011 |

**Note**: Accuracy 97% looks great — but if only 10% have the condition, a model predicting "all negative" gets 90% accuracy yet catches **zero** positives. That's why recall/precision matter more for imbalanced data.

---

## 6.2 The Classification Report (sklearn)

### 💡 Code Snippet

```python
from sklearn.metrics import classification_report, confusion_matrix

print(confusion_matrix(y_true, y_pred))
print(classification_report(y_true, y_pred,
      target_names=['ham','spam']))
```

Output gives per-class **precision, recall, f1-score, support** (support = count of true samples in that class).

### 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "When is accuracy misleading?" | Imbalanced classes (e.g., fraud <1%) |
| "Precision vs Recall — which first?" | Fraud detection → prioritize recall (catch all). Recommendation → precision (don't annoy) |
| "F1 vs Accuracy?" | F1 focuses on positive class balance; accuracy weights all |

---

### 🔄 Visual: which metric should you trust?

```mermaid
flowchart TD
    S["Pick a model metric"] --> Q1{"Classes balanced?"}
    Q1 -->|No, rare events| Q2{"Cost of FN high?\nmissed fraud/disease"}
    Q1 -->|Yes| ACC["Accuracy + ROC-AUC"]
    Q2 -->|Yes| REC["Maximize Recall\n(and PR-AUC)"]
    Q2 -->|No, cost of FP high| PREC["Maximize Precision"]
    Q2 -->|Balance| F1["F1-score"]
    style REC fill:#fee,stroke:#a88
    style PREC fill:#efe,stroke:#8a8
```

**Read it as**: imbalance flips you away from accuracy; then you weigh the cost of the two error types.

## 6.3 ROC Curve & AUC — Threshold-Free Performance

### 🎯 Intuition First

Your model outputs a probability. Where do you draw the "positive" line? The ROC curve shows performance across **every possible threshold** by plotting TPR (y) vs FPR (x).

- **Top-left corner** (TPR=1, FPR=0) = perfect model.
- **Diagonal line** = random guessing (AUC=0.5).
- **Area Under Curve (AUC)** = probability the model ranks a random positive higher than a random negative.

### 📐 Formal Definition

$$AUC = P(\text{score}(x^+) > \text{score}(x^-))$$

ROC curve: parametrized by threshold $t$:
- At each $t$: compute TPR(t), FPR(t), plot point.
- AUC = integral under the curve.

### 🔑 Why AUC Is Robust

- **Threshold-independent**: summarizes overall ranking ability.
- **Imbalance-tolerant**: Not skewed by class ratios like accuracy.
- **Range**: 0.5 (useless) → 1.0 (perfect). 0.7 decent, 0.8 good, 0.9 excellent.

### 🎯 PR Curve vs ROC

| Curve | Axes | Use when |
|-------|------|----------|
| **ROC** | TPR vs FPR | Balanced / general |
| **PR** | Precision vs Recall | **Severely imbalanced** (fraud, rare events) — ROC can look optimistic |

### 🎯 Dry Run of AUC

Ranked predictions (P=positive, N=negative): [P, N, P, P, N]

Pairs (pos, neg): (1,2),(1,4),(3,2),(3,4),(4,2),(4,4) → 6 pairs.
Count pos ranked higher than neg: P at ranks 1,3,4 all beat N at 2,5 → all 6? Let's verify: pos ranks {1,3,4}, neg ranks {2,5}. Every pos (1,3,4) > every neg? pos rank1>neg2? No (1<2). Hmm careful: higher score = better. If ordered by score desc: [P(pos1), N(neg2), P(pos3), P(pos4), N(neg5)] → pos ranks among all: positions 1,3,4; neg at 2,5. Pairs where pos score > neg score: pos at 1 vs neg 2,5 (1>2? score order: pos1 is highest, so yes beats both) → 2; pos at 3 beats neg at 5 → 1; pos at 4 beats neg at 5 →1. Total=4. AUC=4/6=0.667.

### 💡 Code Snippet

```python
from sklearn.metrics import roc_auc_score, roc_curve
auc = roc_auc_score(y_true, y_proba)
fpr, tpr, thresholds = roc_curve(y_true, y_proba)
```

---

## 6.4 Regression Error Metrics (Recap + Expansion)

| Metric | Formula | Use |
|--------|---------|-----|
| **MAE** | $\frac{1}{n}\sum|y_i-\hat{y}_i|$ | Robust, interpretable |
| **MSE** | $\frac{1}{n}\sum(y_i-\hat{y}_i)^2$ | Penalizes large errors |
| **RMSE** | $\sqrt{MSE}$ | Same units as target |
| **MAPE** | $\frac{100}{n}\sum|\frac{y_i-\hat{y}_i}{y_i}|$ | % error |
| **R²** | $1 - SS_{res}/SS_{tot}$ | Variance explained |
| **Adjusted R²** | $1 - (1-R^2)\frac{n-1}{n-p-1}$ | Penalizes extra features |

**Adjusted R²** increases only if new feature improves model more than chance → guards against overfitting by adding useless features.

---

## 6.5 Bias-Variance Tradeoff — The Central Dilemma

### 🎯 Intuition First

You're throwing darts at a target.

- **High bias** = darts cluster far from bullseye (consistent but wrong) → model too simple, **underfits**.
- **High variance** = darts scattered all over (sometimes near, sometimes far) → model too sensitive to training data, **overfits**.

You want low bias AND low variance — but improving one often worsens the other.

### 📐 Formal Definition

Decompose expected test error:

$$\mathbb{E}[(y - \hat{f}(\mathbf{x}))^2] = \underbrace{\text{Bias}^2}_{\text{underfit}} + \underbrace{\text{Variance}}_{\text{overfit}} + \underbrace{\text{Irreducible Noise}}_{\sigma^2}$$

- **Bias**: $\mathbb{E}[\hat{f}] - f$ — error from wrong assumptions.
- **Variance**: $\mathbb{E}[(\hat{f} - \mathbb{E}[\hat{f}])^2]$ — sensitivity to training set.

### 🔑 The U-Shaped Error Curve

As model complexity ↑:
- Bias ↓, Variance ↑
- Total error = U-shape → **sweet spot** at the minimum.

### 🎯 Managing the Tradeoff

| Problem | Symptom | Fix |
|---------|---------|-----|
| **High bias (underfit)** | Train & val error both high | More features, complex model, less reg |
| **High variance (overfit)** | Train error low, val error high | More data, regularization, simpler model, ensemble (bagging) |

### 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "Why not minimize bias to zero?" | Forces complexity → variance explodes |
| "Ensembles and bias-variance?" | Bagging ↓ variance; Boosting ↓ bias |
| "Regularization effect?" | Increases bias slightly, ↓↓ variance → net better |
| "KNN bias-variance?" | k=1: low bias, high variance; large k: opposite |

---

## 6.6 Cross-Validation — Honest Error Estimate

### 🎯 Intuition

Don't trust one train/test split (unlucky split → wrong estimate). **K-Fold CV**: split data into K parts, train on K−1, test on 1, rotate K times, average the scores.

- **k=5 or 10** typical.
- **Stratified K-Fold**: preserves class ratios (classification).
- **Time Series CV**: forward-chaining (no future leakage).

### 💡 Code Snippet

```python
from sklearn.model_selection import cross_val_score
scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')
print(scores.mean(), scores.std())
```

---

## 🎯 Practice Problems

1. **Confusion matrix**: TP=50, FP=30, FN=20, TN=900. Compute recall, precision, specificity, FPR.
   - *Answer*: Recall=50/70=0.714; Prec=50/80=0.625; Spec=900/930=0.968; FPR=30/930=0.032.

2. **Bias-Variance**: Model has train error 2%, val error 18%. Diagnosis?
   - *Answer*: High variance / overfitting. Add regularization, more data.

3. **AUC meaning**: AUC=0.85 means?
   - *Answer*: 85% chance a random positive is scored higher than a random negative.

---

*Next: **Chapter 7: Dimensionality Reduction — PCA** (Eigenvalues, Eigenvectors, variance explained).*