# Chapter 1: Mathematical Foundations

> "Without data, you're just another person with an opinion." — W. Edwards Deming

---

## 1.1 Central Limit Theorem (CLT) — The Backbone of Statistical Inference

### 🎯 Intuition First

Imagine you're at a crowded stadium. You want to know the **average height** of everyone there. You can't measure all 50,000 people. So you randomly pick **30 people**, measure them, and calculate their average height. You write it down.

Then you do it again — another random 30 people. Another average. You repeat this 1,000 times.

Now plot those 1,000 averages. **Magic happens**: The plot forms a beautiful **bell curve (Normal Distribution)**, centered around the *true* population average.

**This is the Central Limit Theorem** — regardless of the original population's shape (skewed, uniform, weird), the *distribution of sample means* becomes approximately Normal when the sample size is large enough (usually n ≥ 30).

### 📐 Formal Definition

> **Central Limit Theorem**: Let $X_1, X_2, ..., X_n$ be a random sample of size $n$ drawn from a population with mean $\mu$ and finite variance $\sigma^2$. Then as $n \to \infty$, the sampling distribution of the sample mean $\bar{X}$ approaches a Normal distribution with:
>
> - **Mean**: $\mu_{\bar{X}} = \mu$
> - **Standard Error**: $\sigma_{\bar{X}} = \frac{\sigma}{\sqrt{n}}$

### 🔑 Key Formulas

| Concept | Formula | Intuition |
|---------|---------|-----------|
| **Sample Mean** | $\bar{X} = \frac{1}{n}\sum_{i=1}^n X_i$ | Average of your sample |
| **Standard Error (SE)** | $SE = \frac{\sigma}{\sqrt{n}}$ | How much sample means vary |
| **Z-score for Sample Mean** | $Z = \frac{\bar{X} - \mu}{\sigma/\sqrt{n}}$ | How many SEs away from true mean |

### 💡 Why CLT Matters for Data Science

1. **Confidence Intervals**: We can say "I'm 95% confident the true mean lies in [lower, upper]"
2. **Hypothesis Testing**: Foundation for t-tests, z-tests
3. **A/B Testing**: Comparing two sample means relies on CLT
4. **Model Evaluation**: Cross-validation scores follow CLT

### 🔄 Visual: how the sampling distribution of the mean is born

```mermaid
flowchart TD
    POP["Population\n(any shape)"] --> S1["Random sample 1\nn=30 -> xbar1"]
    POP --> S2["Random sample 2\nn=30 -> xbar2"]
    POP --> Sk["Random sample k\nn=30 -> xbark"]
    S1 --> H["Histogram of xbar1..xbark"]
    S2 --> H
    Sk --> H
    H --> B["Bell curve!\nNormal, mean=mu, SE=sigma/sqrt(n)"]
    style B fill:#efe,stroke:#8a8
```

**Read it as**: draw many samples, compute each mean, pile the means up — the pile is Normal even if the population wasn't.

### 🎯 Interview Nuggets

| Question | Answer |
|----------|--------|
| "When does CLT fail?" | Small samples (n < 30) from highly skewed/heavy-tailed distributions; Cauchy distribution (no finite variance) |
| "Why n ≥ 30?" | Rule of thumb — Berry-Esseen theorem bounds convergence rate. For very skewed data, need n > 100+ |
| "Population vs Sample SE?" | Population: $\sigma/\sqrt{n}$. Sample (unknown $\sigma$): $s/\sqrt{n}$ → use t-distribution |

---

## 1.2 Probability Basics — Quantifying Uncertainty

### 🎯 Intuition First

Probability is **the language of uncertainty**. When you say "there's a 70% chance of rain," you're expressing a *degree of belief* based on evidence.

- **0** = Impossible
- **1** = Certain
- **0.5** = "I have no idea / equally likely"

### 📐 Formal Definitions

> **Sample Space ($\Omega$)**: Set of all possible outcomes.
> - Coin flip: $\Omega = \{H, T\}$
> - Dice roll: $\Omega = \{1, 2, 3, 4, 5, 6\}$
>
> **Event ($A$)**: A subset of $\Omega$. $A \subseteq \Omega$
> - "Even number on dice": $A = \{2, 4, 6\}$
>
> **Probability Axioms (Kolmogorov)**:
> 1. $P(A) \geq 0$ for all $A$
> 2. $P(\Omega) = 1$
> 3. If $A_1, A_2, ...$ are mutually exclusive: $P(\cup A_i) = \sum P(A_i)$

### 🔑 Key Rules & Formulas

| Rule | Formula | When to Use |
|------|---------|-------------|
| **Complement** | $P(A^c) = 1 - P(A)$ | "Not A" |
| **Addition** | $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ | Either A or B (or both) |
| **Mutually Exclusive** | $P(A \cup B) = P(A) + P(B)$ | A and B cannot happen together |
| **Conditional** | $P(A|B) = \frac{P(A \cap B)}{P(B)}$ | Probability of A *given* B happened |
| **Multiplication** | $P(A \cap B) = P(A|B)P(B) = P(B|A)P(A)$ | A and B both happen |
| **Independence** | $P(A \cap B) = P(A)P(B)$ | A doesn't affect B |
| **Bayes' Theorem** | $P(A|B) = \frac{P(B|A)P(A)}{P(B)}$ | Updating beliefs with new evidence |

### 🎯 Example: Medical Test

A disease affects **1%** of population. Test is **99% accurate** (99% sensitivity, 99% specificity). You test **positive**. What's P(actually have disease | positive)?

**Bayes' Theorem**:
- $P(Disease) = 0.01$
- $P(Positive|Disease) = 0.99$
- $P(Positive|No Disease) = 0.01$

$$P(Disease|Positive) = \frac{0.99 \times 0.01}{0.99 \times 0.01 + 0.01 \times 0.99} = \frac{0.0099}{0.0198} = 0.5$$

**Result**: Only **50% chance** you actually have it! **Base rate neglect** — the low prevalence dominates.

---

## 1.3 Random Variables & Distributions

### 🎯 Intuition

A **Random Variable (RV)** is a *function* mapping outcomes to numbers. It's not "random" or a "variable" — it's a deterministic function!

- **Discrete RV**: Countable values (dice roll, number of clicks)
- **Continuous RV**: Uncountable values (height, time, temperature)

### 📐 Key Distributions You Must Know

| Distribution | Type | Parameters | Use Case |
|--------------|------|------------|----------|
| **Bernoulli** | Discrete | $p$ | Single trial (click/no click) |
| **Binomial** | Discrete | $n, p$ | n independent Bernoulli trials |
| **Poisson** | Discrete | $\lambda$ | Count of rare events in fixed interval |
| **Uniform** | Continuous | $a, b$ | All values equally likely |
| **Normal (Gaussian)** | Continuous | $\mu, \sigma^2$ | Natural phenomena, CLT |
| **Exponential** | Continuous | $\lambda$ | Time between events |
| **Beta** | Continuous | $\alpha, \beta$ | Probabilities/proportions (0 to 1) |

### 🔑 Normal Distribution — The King

> **Standard Normal**: $Z \sim N(0, 1)$
>
> **Any Normal**: $X \sim N(\mu, \sigma^2)$ → $Z = \frac{X - \mu}{\sigma}$

**Empirical Rule (68-95-99.7)**:
- 68% within $\mu \pm 1\sigma$
- 95% within $\mu \pm 2\sigma$ (actually 1.96)
- 99.7% within $\mu \pm 3\sigma$

---

## 1.4 Expectation, Variance & Moments

### 🎯 Intuition

- **Expectation (Mean)**: Long-run average if you repeat infinitely
- **Variance**: How "spread out" from the mean
- **Standard Deviation**: Variance in original units (square root)

### 📐 Formal Definitions

For a **discrete** RV $X$ with PMF $P(X=x)$:
$$\mathbb{E}[X] = \sum_x x \cdot P(X=x)$$

For a **continuous** RV $X$ with PDF $f(x)$:
$$\mathbb{E}[X] = \int_{-\infty}^{\infty} x f(x) dx$$

**Variance**:
$$\text{Var}(X) = \mathbb{E}[(X - \mu)^2] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$

**Properties**:
| Property | Formula |
|----------|---------|
| Linearity of Expectation | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ |
| Variance (independent) | $\text{Var}(aX + bY) = a^2\text{Var}(X) + b^2\text{Var}(Y)$ |
| Covariance | $\text{Cov}(X,Y) = \mathbb{E}[XY] - \mathbb{E}[X]\mathbb{E}[Y]$ |
| Correlation | $\rho_{XY} = \frac{\text{Cov}(X,Y)}{\sigma_X \sigma_Y} \in [-1, 1]$ |

---

## 1.5 Sampling Distributions — The Bridge to Inference

### 🎯 Why This Matters

We **never** know the true population parameters ($\mu, \sigma$). We only have **sample statistics** ($\bar{x}, s$). Sampling distributions tell us: *"If I repeated this experiment many times, how would my statistic behave?"*

### 📐 Key Sampling Distributions

| Statistic | Distribution | Degrees of Freedom |
|-----------|--------------|-------------------|
| Sample Mean ($\bar{X}$) | $\approx N(\mu, \sigma^2/n)$ (CLT) | — |
| Sample Mean (unknown $\sigma$) | $t_{n-1}$ | $n-1$ |
| Sample Variance ($S^2$) | $\frac{(n-1)S^2}{\sigma^2} \sim \chi^2_{n-1}$ | $n-1$ |
| Ratio of Variances | $F_{n_1-1, n_2-1}$ | $n_1-1, n_2-1$ |

### 🎯 Interview Questions on Sampling

| Question | Answer |
|----------|--------|
| "What's the difference between standard deviation and standard error?" | SD: spread of *data points*. SE: spread of *sample means* across repeated samples. $SE = SD/\sqrt{n}$ |
| "Why does SE decrease with sample size?" | $\sqrt{n}$ in denominator — more data = more precision |
| "When to use t vs z?" | Known $\sigma$ → z. Unknown $\sigma$ (estimate $s$) → t. Large n: t ≈ z |

---

## 1.6 Summary Cheatsheet

| Concept | Formula | Key Insight |
|---------|---------|-------------|
| **CLT** | $\bar{X} \sim N(\mu, \sigma^2/n)$ | Sample means → Normal |
| **Standard Error** | $SE = \sigma/\sqrt{n}$ | Precision of sample mean |
| **Bayes' Theorem** | $P(A|B) = \frac{P(B|A)P(A)}{P(B)}$ | Update priors with evidence |
| **Expectation** | $\mathbb{E}[X] = \sum x P(x)$ | Long-run average |
| **Variance** | $\text{Var}(X) = \mathbb{E}[X^2] - \mathbb{E}[X]^2$ | Spread around mean |
| **Correlation** | $\rho = \frac{\text{Cov}}{\sigma_X \sigma_Y}$ | Linear relationship strength |

---

## 🎯 Practice Problems

1. **CLT Application**: Population mean = 100, SD = 15. Sample n = 36. What's P($\bar{X} > 105$)?
   - *Solution*: $SE = 15/\sqrt{36} = 2.5$. $Z = (105-100)/2.5 = 2$. P(Z > 2) = 0.0228

2. **Bayes**: 2% disease rate. Test: 95% sensitive, 90% specific. Positive test → P(Disease)?
   - *Solution*: $\frac{0.95 \times 0.02}{0.95 \times 0.02 + 0.10 \times 0.98} = \frac{0.019}{0.117} \approx 16.2\%$

3. **Variance**: X ~ Bernoulli(p). What's Var(X)?
   - *Solution*: $\mathbb{E}[X] = p$, $\mathbb{E}[X^2] = p$. Var = $p - p^2 = p(1-p)$

---

*Next: **Chapter 2: Statistical Inference** — Hypothesis Testing, Confidence Intervals, p-values, and the traps everyone falls into.*