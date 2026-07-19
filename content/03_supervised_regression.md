# Chapter 3: Supervised Learning — Regression

> "Prediction is very difficult, especially if it's about the future." — Niels Bohr

Regression predicts a **continuous number** (price, temperature, clicks). This chapter covers Linear Regression, Isotonic Regression, and the error metrics that judge them.

---

## 3.1 Linear Regression — The Foundation

### 🎯 Intuition First

You plot house price vs. square footage. Points roughly form a line. Linear regression draws the **single straight line** that best fits all points.

**"Best fit"** = minimizes total squared vertical distance from points to the line.

### 📐 Formal Definition

For a single feature (Simple Linear Regression):

$$y = \beta_0 + \beta_1 x + \epsilon$$

- $\beta_0$ = intercept (value of $y$ when $x=0$)
- $\beta_1$ = slope (change in $y$ per unit change in $x$)
- $\epsilon$ = random error term, assumed $\epsilon \sim N(0, \sigma^2)$

**Multiple Linear Regression** (many features):

$$y = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + ... + \beta_p x_p + \epsilon$$

In matrix form: $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$

### 🔑 Ordinary Least Squares (OLS)

Find $\boldsymbol{\beta}$ that minimizes **Sum of Squared Residuals (SSR)**:

$$SSR = \sum_{i=1}^n (y_i - \hat{y}_i)^2 = \sum (y_i - \mathbf{x}_i^T \boldsymbol{\beta})^2$$

**Closed-form solution**:

$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

### 📋 Assumptions of Linear Regression (Interview Gold)

| # | Assumption | What it means | If violated |
|---|-----------|---------------|-------------|
| 1 | **Linearity** | $y$ is linear in $\beta$ | Fit curves / transform features |
| 2 | **Independence** | Errors uncorrelated | Use time-series models |
| 3 | **Homoscedasticity** | Constant error variance | Weighted least squares |
| 4 | **Normality of errors** | $\epsilon \sim N(0,\sigma^2)$ | Robust methods / large n OK |
| 5 | **No multicollinearity** | Features not perfectly correlated | Drop/VIF check/regularize |

### 🎯 Dry Run Example (Simple)

Data: Hours studied vs. exam score.

| Hours (x) | Score (y) |
|-----------|-----------|
| 1 | 55 |
| 2 | 65 |
| 3 | 70 |
| 4 | 80 |
| 5 | 90 |

Mean: $\bar{x}=3, \bar{y}=72$

$$\beta_1 = \frac{\sum(x_i-\bar{x})(y_i-\bar{y})}{\sum(x_i-\bar{x})^2}$$

Numerator: $(-2)(-17)+(-1)(-7)+(0)(-2)+(1)(8)+(2)(18) = 34+7+0+8+36 = 85$  
Denominator: $4+1+0+1+4 = 10$  
$\beta_1 = 85/10 = 8.5$  
$\beta_0 = \bar{y} - \beta_1\bar{x} = 72 - 8.5(3) = 72 - 25.5 = 46.5$

**Line**: $Score = 46.5 + 8.5 \times Hours$

Predict for 6 hours: $46.5 + 8.5(6) = 97$ ✅

### 💡 Code Snippet

```python
import numpy as np
from sklearn.linear_model import LinearRegression

X = np.array([[1],[2],[3],[4],[5]])
y = np.array([55,65,70,80,90])

model = LinearRegression().fit(X, y)
print(model.intercept_, model.coef_)  # 46.5, [8.5]
print(model.predict([[6]]))           # [97.]
```

---

### 🔄 Visual: which regression model should I pick?

```mermaid
flowchart TD
    Q1{"Relationship known\nmonotonic?"} -->|Yes| Q2{"Strictly straight\nline?"}
    Q1 -->|No, curved/unknown| SPL["Spline / GAM"]
    Q2 -->|Yes| LIN["Linear Regression\nOLS"]
    Q2 -->|No, increasing/decreasing| ISO["Isotonic Regression\nshape-constrained"]
    Q1 -->|Many features, nonlinear| REG["Regularized / Tree-based"]
    style ISO fill:#efe,stroke:#8a8
    style LIN fill:#eef,stroke:#88a
```

**Read it as**: if you *know* the trend only goes one way but isn't a straight line, isotonic is the safe, interpretable choice.

## 3.2 Isotonic Regression — Monotonic Shapes Without a Slope

### 🎯 Intuition First

Sometimes you *know* the relationship must be **monotonic** (always increasing or always decreasing) but **not necessarily straight**.

Example from your work: **discount % vs. booking probability** — more discount → more bookings, but the shape can be curved. Linear regression might produce a decreasing segment (nonsense). Isotonic regression forces the curve to never decrease.

### 📐 Formal Definition

> Isotonic Regression finds a fit $\hat{y}$ that minimizes $\sum (y_i - \hat{y}_i)^2$ **subject to** the constraint $\hat{y}_1 \leq \hat{y}_2 \leq ... \leq \hat{y}_n$ (for increasing).

It's a **non-parametric, shape-constrained** regression. The solution is a **step function** (piecewise constant) using the **Pool Adjacent Violators Algorithm (PAVA)**.

### 🔑 PAVA — Dry Run (The Core Algorithm)

Given points sorted by $x$: (1,55), (2,65), (3,70), (4,40), (5,90)

Constraint: fitted values must be **non-decreasing** in $x$.

| Step | Data | Action | Result |
|------|------|--------|--------|
| 1 | (1,55) | Start | block=[55] |
| 2 | (2,65) | 65 ≥ 55 OK | block=[55,65] |
| 3 | (3,70) | 70 ≥ 65 OK | block=[55,65,70] |
| 4 | (4,40) | **40 < 70 VIOLATES** | Merge adjacent violators (70,40) → average = (70+40)/2 = **55** |
| 5 | Re-check | block now 55,65,**55** → 55 < 65 VIOLATES | Merge (65,55) → avg = 60 |
| 6 | Final | block = [55, 60, 60, 60, 90] | monotonic! |

**Fitted values**: $x=1\to55,\; 2\to60,\; 3\to60,\; 4\to60,\; 5\to90$

Notice how the impossible drop was "flattened" into a non-decreasing step function.

### 💡 Code Snippet

```python
from sklearn.isotonic import IsotonicRegression
import numpy as np

x = np.array([1,2,3,4,5])
y = np.array([55,65,70,40,90])

iso = IsotonicRegression(increasing=True, out_of_bounds='clip')
iso.fit(x, y)
print(iso.predict(x))  # [55. 60. 60. 60. 90.]
```

### 🎯 Why This Appears in Your Interviews (Gojek context)

You built **monotonic discount-response models** with Isotonic Regression across 12+ segments. The interviewer will ask:

| Question | Answer |
|----------|--------|
| "Why not linear regression?" | Linear can violate monotonicity → predicts *less* booking at *higher* discount. Business-invalid. |
| "Why not a free curve (spline)?" | Splines can wiggle downward — violates the known economics of discounts. |
| "What's the trade-off?" | Isotonic is less flexible (can underfit if true shape isn't monotonic). PAVA is $O(n)$. |

---

## 3.3 Error Metrics — How Bad Is the Guess?

### 🎯 Intuition First

A model says house = \$300k, real = \$320k. Error = \$20k. But across 1000 houses, how do we summarize? Different metrics answer differently.

### 📐 Formal Definitions

| Metric | Formula | Intuition | Sensitive to outliers? |
|--------|---------|-----------|------------------------|
| **MAE** (Mean Absolute Error) | $\frac{1}{n}\sum |y_i - \hat{y}_i|$ | Avg absolute error | No (robust) |
| **MSE** (Mean Squared Error) | $\frac{1}{n}\sum (y_i - \hat{y}_i)^2$ | Penalizes big errors heavily | Yes (squared) |
| **RMSE** (Root MSE) | $\sqrt{MSE}$ | MSE in original units | Yes |
| **MAPE** (Mean Abs % Error) | $\frac{100}{n}\sum |\frac{y_i-\hat{y}_i}{y_i}|$ | % error — scale-free | Yes (if $y_i\approx 0$) |
| **R²** (R-squared) | $1 - \frac{SS_{res}}{SS_{tot}}$ | % variance explained | Indirectly |

### 🔑 SS Notation

- $SS_{tot} = \sum (y_i - \bar{y})^2$ (total variation)
- $SS_{res} = \sum (y_i - \hat{y}_i)^2$ (unexplained variation)
- $R^2 \in (-\infty, 1]$; 1 = perfect, 0 = mean baseline

### 🎯 Worked Example

Predictions: [100, 200, 300], Actuals: [110, 190, 320]

| Metric | Calculation | Value |
|--------|-------------|-------|
| MAE | (10+10+20)/3 | 13.33 |
| MSE | (100+100+400)/3 | 200 |
| RMSE | $\sqrt{200}$ | 14.14 |
| MAPE | (9.1%+5%+6.7%)/3 ×100 | 6.9% |

### 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "MAE vs RMSE?" | RMSE penalizes large errors more (squared). Use RMSE if big errors are costly. |
| "Can R² be negative?" | Yes — if model worse than predicting the mean. |
| "MAPE gotcha?" | Undefined/explodes when actual = 0; asymmetric (over-forecast penalty ≠ under). |

---

## 3.4 Regularized Regression (Brief Bridge)

To prevent overfitting when features are many, add a penalty:

| Type | Penalty | Effect |
|------|---------|--------|
| **Ridge (L2)** | $\lambda \sum \beta_j^2$ | Shrinks coefficients, keeps all |
| **Lasso (L1)** | $\lambda \sum |\beta_j|$ | Can zero out features (selection) |
| **Elastic Net** | $\lambda_1\sum|\beta_j| + \lambda_2\sum\beta_j^2$ | Mix of both |

---

## 🎯 Practice Problems

1. **OLS by hand**: Data (1,2),(2,3),(3,5). Find $\beta_0, \beta_1$.
   - *Answer*: $\bar{x}=2,\bar{y}=3.33$; $\beta_1 = \frac{(−1)(−1.33)+(0)(−0.33)+(1)(1.67)}{2} = \frac{3}{2}=1.5$; $\beta_0 = 3.33 - 1.5(2) = 0.33$

2. **Isotonic**: x=[1,2,3,4], y=[10,8,12,9]. Fit increasing isotonic.
   - *Answer*: PAVA → merge (10,8)→9, then (9,12,9): 12>9 violates, merge (12,9)→10.5, then (9,10.5) OK. Final: [9,9,10.5,10.5]

3. **Metric choice**: Predicting rare fraud amounts where a few huge frauds matter most. Which metric?
   - *Answer*: RMSE or MSE (penalizes large misses).

---

*Next: **Chapter 4: Supervised Learning — Classification** (Logistic Regression, Decision Trees, KNN).*