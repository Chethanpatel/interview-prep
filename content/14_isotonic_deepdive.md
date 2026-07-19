# Chapter 14: Isotonic Regression — Deep Dive

> "Sometimes the most powerful model is the one that respects what you already know about the world." — Adapted

This is a focused, interview-ready deep dive on **Isotonic Regression** — the shape-constrained model Chethan used at Gojek to build monotonic discount-response curves across 12+ customer segments. Read it bottom-to-top and you should be able to both *use* it and *explain it* to any interviewer.

---

## 14.1 Intuition First — Why a Straight Line Lies

Imagine you work on discount strategy. You plot **discount %** (x) against **booking probability** (y). Common sense says: *more discount should never decrease the chance a user books.* The true relationship is **monotonic increasing** — flat or up, never down.

You fit a **linear regression** line. Because real data is noisy, the line might dip between 30% and 40% discount — predicting that a *bigger* discount gives a *lower* booking probability. That is **business-invalid**: you would never ship a strategy that says "give more discount to get fewer bookings."

### 🔄 Visual: the problem linear regression creates

```mermaid
flowchart TD
    D["Discount % -> Booking prob"] --> L["Fit OLS line"]
    L --> BAD["Line dips at 30-40%:\nimplies MORE discount = FEWER bookings"]
    BAD --> WHY["Why? Noise + global straight-line constraint"]
    WHY --> FIX["Fix: force the fit to be\nNON-DECREASING (monotonic)"]
    style BAD fill:#fee,stroke:#a88
    style FIX fill:#efe,stroke:#8a8
```

**Isotonic regression** solves exactly this: it finds the best-fitting curve that is *allowed* to bend, but is **never allowed to decrease**. The cost is that it can only produce a **monotonic** shape — if the true relationship isn't monotonic, isotonic will mislead you (we'll cover that trade-off).

---

## 14.2 Formal Definition

Given observations \((x_i, y_i)\) with the \(x_i\) sorted ascending, isotonic regression finds fitted values \(\hat{y}_i\) that minimize the sum of squared errors **subject to a monotonicity constraint**:

\[
\text{minimize } \sum_{i=1}^n (y_i - \hat{y}_i)^2
\quad\text{subject to}\quad
\hat{y}_1 \le \hat{y}_2 \le \cdots \le \hat{y}_n
\]

- **Non-decreasing** version shown (use \(\ge\) for non-increasing).
- It is **non-parametric**: no coefficients \(\beta\) to estimate; the fit is a sequence of step values.
- The solution is a **piecewise-constant step function** (a "staircase"): groups of adjacent points that violate monotonicity get merged to a common value (their average).

The general (pool-adjacent-violators) estimator is the unique minimizer. In matrix form it's a **quadratic program with order constraints**, but it has a beautiful \(O(n)\) exact algorithm (PAVA, next).

---

## 14.3 The PAVA Algorithm (Pool Adjacent Violators Algorithm)

PAVA walks left to right. Whenever two adjacent blocks violate the monotonicity constraint, it **pools** (merges) them into one block whose value is the **weighted average** of all points inside. It then checks the merged block against its neighbors and merges again if needed — "pooling the adjacent violators."

### 🔄 Visual: PAVA step by step

```mermaid
flowchart TD
    S["Sort points by x ascending"] --> SC["Scan adjacent blocks"]
    SC --> Q{"Block i value > Block i+1?"}
    Q -->|No, OK| NEXT["Move to next pair"]
    Q -->|Yes, VIOLATION| POOL["Pool them: merge into one block\nvalue = weighted mean of merged points"]
    POOL --> BACK["Re-check merged block vs its LEFT neighbor"]
    BACK --> Q
    NEXT --> Q
    Q -->|All consistent| DONE["Staircase fit ready"]
    style POOL fill:#efe,stroke:#8a8
    style DONE fill:#eef,stroke:#88a
```

**Key property**: once a block is formed, its value never changes again — PAVA makes a single left-to-right pass (with backtracking merges), so it is \(O(n)\) and exact.

---

## 14.4 Dry Run — Worked Example on Discount → Booking Probability

Suppose 5 discount levels with observed booking probabilities:

| x (discount %) | y (booking prob) |
|---|---|
| 5  | 0.10 |
| 10 | 0.18 |
| 15 | 0.22 |
| 20 | 0.15 |
| 25 | 0.30 |

Already sorted by x. Start: each point is its own block with its own value.

**Scan pair (15→20):** block at 15 has value 0.22, block at 20 has value 0.15. Since \(0.22 > 0.15\), this **violates** non-decreasing → **pool** them.

Merged block = weighted mean of the two points (equal weight here):
\[
\frac{0.22 + 0.15}{2} = 0.185
\]

Now blocks are: `[0.10]`, `[0.18]`, `[0.185]`, `[0.30]` at x = 5, 10, {15,20}, 25.

**Re-check merged block vs its left neighbor (0.18 at x=10):** \(0.18 \le 0.185\) → OK, no violation.

**Scan pair (10→merged):** 0.18 ≤ 0.185 → OK.
**Scan pair (5→10):** 0.10 ≤ 0.18 → OK.

Final fitted values:

| x | fitted \(\hat{y}\) |
|---|---|
| 5  | 0.10 |
| 10 | 0.18 |
| 15 | 0.185 |
| 20 | 0.185 |
| 25 | 0.30 |

The impossible dip (0.22 → 0.15) is gone — replaced by a flat step at 0.185. The curve is now monotone non-decreasing.

Contrast with OLS on the same data: a least-squares line would likely slope downward in the 15→20 region, predicting *fewer* bookings at *higher* discount — exactly the business-invalid behavior isotonic removes.

---

## 14.5 A Second Dataset (8 points) — See the Staircase

| x | y  |
|---|----|
| 5  | 0.10 |
| 10 | 0.20 |
| 15 | 0.18 |
| 20 | 0.25 |
| 25 | 0.22 |
| 30 | 0.35 |
| 35 | 0.33 |
| 40 | 0.45 |

PAVA merges (10,15)→0.19, then re-checks (5, merged): 0.10 ≤ 0.19 OK. Merges (20,25)→0.235, re-check (15-block 0.19 ≤ 0.235) OK. Merges (30,35)→0.34, re-check OK. Final staircase:

`[0.10, 0.19, 0.19, 0.235, 0.235, 0.34, 0.34, 0.45]`

Notice the **flat plateaus** — that is the signature of isotonic regression.

---

## 14.6 Python — scikit-learn in Practice

```python
import numpy as np
from sklearn.isotonic import IsotonicRegression
import matplotlib.pyplot as plt

x = np.array([5, 10, 15, 20, 25], dtype=float)
y = np.array([0.10, 0.18, 0.22, 0.15, 0.30])

iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
iso.fit(x, y)
y_fit = iso.predict(x)

print("x     :", x)
print("y_obs :", y)
print("y_fit :", np.round(y_fit, 3))
# x     : [ 5 10 15 20 25]
# y_obs : [0.1  0.18 0.22 0.15 0.3 ]
# y_fit : [0.1  0.18 0.185 0.185 0.3 ]

# Predict for a NEW discount not in training:
print(iso.predict([12.5, 22.0]))   # interpolates within range; clips outside
```

- `increasing=True` → non-decreasing. Use `False` for non-increasing.
- `out_of_bounds="clip"` → values below min x clamp to first fit, above max x clamp to last fit (safe for production).
- For a **per-segment** model (your Gojek setup), fit one `IsotonicRegression` per customer segment.

---

## 14.7 Comparison — Which Model When?

### 🔄 Visual: choosing a regression model

```mermaid
flowchart TD
    Q1{"Relationship known monotonic?"} -->|Yes| Q2{"Strictly a straight line?"}
    Q1 -->|No, curved/unknown| SPL["Spline / GAM"]
    Q2 -->|Yes| LIN["Linear Regression (OLS)"]
    Q2 -->|No, only up/down known| ISO["Isotonic Regression"]
    Q1 -->|Many features, nonlinear| TREE["Tree / GBM (can add monotone_constraint)"]
    style ISO fill:#efe,stroke:#8a8
```

| Model | Monotonic guarantee | Flexibility | Overfit risk | Interpretability |
|-------|--------------------|-------------|--------------|------------------|
| Linear Regression | Only if coefficient sign fixed | Low (1 slope) | Low | High |
| **Isotonic** | **Yes (by construction)** | Medium (staircase) | Medium (can overfit noise) | High (step curve) |
| Spline / GAM | No (can wiggle down) | High | Higher | Medium |
| Monotonic GBM | Yes (via `monotone_constraints`) | High | Medium (regularized) | Low |

**Takeaway**: when you *know* the direction but not the exact shape, isotonic (or a monotonic GBM) is the safe, defensible choice.

---

## 14.8 The Gojek Context — Why Isotonic Was the Right Call

At Gojek, Chethan built **monotonic discount-response models using Isotonic Regression across 12+ customer segments**, modeling booking probability over a **0–50% discount range** to power discount decision strategies. The fitted curve then fed a **constrained optimization framework (PuLP)** that allocated discounts across **20M+ users** under Cost-to-GTV and revenue guardrails.

Why isotonic specifically:
- **Economics is monotonic**: more discount → more bookings, by domain knowledge. A free spline could dip downward and produce a strategy that *lowers* bookings with *higher* discounts — invalid and unshippable.
- **Interpretability**: stakeholders can read the staircase ("at 20–30% discount, booking prob ≈ 0.185") and trust it.
- **Robustness**: no coefficient to misinterpret; the shape is data-driven within the monotonic envelope.

What interviewers probe (and the crisp answers):

| Question | Answer |
|----------|--------|
| "Why not linear regression?" | Linear can violate monotonicity → predicts fewer bookings at higher discount (business-invalid). |
| "Why not a spline / GAM?" | Splines can wiggle downward — violates the known economics of discounts. |
| "What's the trade-off?" | Isotonic is less flexible; if the true shape isn't monotonic it will mislead. Also can overfit noise into tiny steps. |
| "How did you scale to 20M users?" | Fit one isotonic curve per segment (12+), then a MILP (PuLP) allocates discounts using those curves as the response function. |

---

## 14.9 Pros, Cons & Pitfalls

| Pros | Cons / Pitfalls |
|------|-----------------|
| Guarantees monotonic shape (domain knowledge respected) | Assumes the true relationship IS monotonic |
| Non-parametric, no coefficient interpretation needed | Can overfit noisy data into many tiny steps |
| Exact \(O(n)\) solution (PAVA) | Only models a **1-D** relationship (one feature x) |
| Interpretable staircase | Extrapolation: needs `out_of_bounds` policy (clip recommended) |
| Great for calibration / probability curves | Sensitive to outliers in y (squared error) |

**Mitigations**:
- Use `out_of_bounds="clip"` in production.
- If you suspect non-monotonicity, validate with a spline and compare.
- For many features, switch to a monotonic GBM (`monotone_constraints` in XGBoost/LightGBM).

---

## 14.10 Related Ideas

- **Ordinal regression**: isotonic is the unpooled version of modeling ordered outcomes.
- **PAVA complexity**: \(O(n)\) — one pass with merges.
- **Monotonic constraints in boosting**: XGBoost/LightGBM accept `monotone_constraints={'x': 1}` to force a feature's effect monotone while keeping the power of gradients — a natural "upgrade" from isotonic when you have many features.
- **Isotonic for calibration**: post-hoc calibrator (`sklearn.isotonic.IsotonicRegression` as a probability calibrator) turns raw model scores into monotonic, well-calibrated probabilities.

---

## 14.11 Interview Script — Say This Out Loud

> "Isotonic regression fits a curve that minimizes squared error **subject to being non-decreasing**. It's non-parametric — the solution is a staircase produced by the Pool Adjacent Violators Algorithm, which pools adjacent points that violate monotonicity into their weighted average. I used it at Gojek to model booking probability as a function of discount across 12+ segments, because the economics are monotonic — more discount should never reduce bookings — and a straight line or free spline could have predicted the opposite, which would be unshippable. The fitted curves then fed a PuLP optimizer that allocated discounts across 20M+ users under cost and revenue guardrails. The trade-off is that it assumes monotonicity holds and can overfit noise, so for multi-feature problems I'd use a monotonic GBM instead."

### 🔑 Follow-up Q&A

| Follow-up | Crisp answer |
|-----------|--------------|
| "PAVA complexity?" | \(O(n)\), single left-to-right pass with merges. |
| "What if not monotonic?" | Isotonic misleads; use spline/GBM; validate assumption first. |
| "How does it handle new x?" | Interpolates within range; `out_of_bounds='clip'` clamps outside. |
| "Vs logistic for probabilities?" | Isotonic is for a continuous x→continuous y; for binary labels use logistic, then optionally isotonic-calibrate. |
| "Overfitting?" | Yes — many tiny steps; regularize by merging or use monotonic GBM. |

---

## 14.12 Practice Problems

1. **PAVA**: x=[1,2,3,4], y=[10,8,12,9]. Fit non-decreasing isotonic.
   - *Answer*: (10,8) violates → pool → 9. Re-check (9,12): 9≤12 OK. (12,9) violates → pool → 10.5. Re-check (9-block,10.5): OK. Final: [9, 9, 10.5, 10.5].

2. **Why clip?** Predict discount 60% when model trained on 0–50%.
   - *Answer*: Without clip, isotonic extrapolates flat (last value) anyway, but `clip` makes the policy explicit and safe.

3. **Compare to linear** on the 5-point discount data: which predicts higher booking at 22%?
   - *Answer*: Isotonic gives 0.185 (flat from 15–20 merged, then up to 0.30 at 25 → at 22 it's still ~0.185 or interpolated). Linear would dip below — illustrating the business risk.

---

*Next: **Chapter 15 — XGBoost Deep Dive** (split-gain formula, Gojek fraud detection, interview script).*
