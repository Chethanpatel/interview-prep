# Chapter 2: Statistical Concepts — The Logic of Data-Driven Decisions

> "In God we trust. All others must bring data." — W. Edwards Deming

---

## 2.1 Hypothesis Testing — The Scientific Method in Statistics

### 🎯 Intuition First

You’re a detective. Someone claims: *"Our new website design converts users at 15%!"*  

You doubt them. How do you challenge this?  

You set up a statistical test:  
- **Null Hypothesis ($H_0$)**: The claim is true (conversion = 15%).  
- **Alternative Hypothesis ($H_a$)**: The claim is false (conversion ≠ 15%).  

You collect sample data. If evidence strongly contradicts $H_0$ → **reject the claim**. Otherwise → **fail to reject** (not "accept").

### 📐 Formal Definitions

> **Null Hypothesis ($H_0$)**: The default/neutral claim. Often represents "no effect" or "status quo."  
> **Alternative Hypothesis ($H_a$)**: The claim we’re testing against. Often represents "there is an effect."

**Types of Tests**:  
| Type | Test | When Used |  
|------|------|-----------|  
| **Two-tailed** | $H_0: \mu = \mu_0$ vs. $H_a: \mu \neq \mu_0$ | Effect could be higher or lower |  
| **One-tailed (right)** | $H_a: \mu > \mu_0$ | Effect is believed to be higher only |  
| **One-tailed (left)** | $H_a: \mu < \mu_0$ | Effect is believed to be lower only |

### 🔑 Test Statistic

Given sample data:  
- Calculate: $t = \frac{\bar{x} - \mu_0}{s/\sqrt{n}}$ (unknown population SD)  
- If $\sigma$ known: $Z = \frac{\bar{x} - \mu_0}{\sigma/\sqrt{n}}$  

### 🎯 Example: Coffee Consumption Study

**Claim**: Regular coffee drinkers have caffeine level = 120 mg/day (population mean).  
**Sample**: n=40, $\bar{x}=132$ mg/day, $s=20$ mg.  

$t = \frac{132 - 120}{20/\sqrt{40}} = \frac{12}{3.16} \approx 3.8$  

Compare to critical $t$ (df=39, $\alpha=0.05$, two-tailed) → ~2.02.  

**Verdict**: $t=3.8 > 2.02$ → **Reject $H_0$**. Evidence contradicts the claim.

---

### 🔄 Visual: the hypothesis-testing decision flow

```mermaid
flowchart TD
    S["State H0 and Ha"] --> D["Choose alpha = 0.05"]
    D --> T["Compute test statistic\n(t or z)"]
    T --> P["Find p-value"]
    P --> Q{"p < alpha?"}
    Q -->|Yes| REJ["Reject H0\nevidence is surprising"]
    Q -->|No| FAIL["Fail to reject H0\nnot enough evidence"]
    style REJ fill:#fee,stroke:#a88
    style FAIL fill:#eef,stroke:#88a
```

**Read it as**: small p-value = "this data would be unlikely if H0 were true" → reject the null.

## 2.2 p-values — How Surprised Are You?

### 🎯 Intuition First

Imagine you shuffled a deck of cards and drew 4 aces in a row. How likely is this if the deck is fair?  

A tiny p-value would make you suspect the deck is rigged.

**p-value**: Probability of observing data *as extreme or more extreme*, **assuming $H_0$ is true**.

- **Small p-value (< 0.05)** → Strong evidence against $H_0$  
- **Large p-value (≥0.05)** → Weak evidence against $H_0$  

### 📐 Formal Definition

> **p-value**: $P(T \geq |t_{obs}| | H_0)$ (two-tailed).  
For one-tailed tests, adjust accordingly.  

### 🔑 Misconceptions to Avoid

| False Belief | Reality |  
|--------------|---------|  
| p-value = P($H_0$ is true) | No! p-value ≠ probability of hypotheses |  
| p = 0.05 → 95% chance result is real | Nope. 5% false-positive rate under repeated testing |  
| "Failing to reject $H_0$" = "Accepting $H_0$" | Incorrect! "Fail to reject" means *insufficient evidence* |

### 🎯 Example: Website Conversion

**Claim**: New landing page increases conversion rate.  
**Old**: 12% → **New**: Observed 15% from n=200 visitors.  

$\hat{p} = 0.15$, $p_0 = 0.12$  
$Z = \frac{0.15 - 0.12}{\sqrt{0.12(1-0.12)/200}} = \frac{0.03}{0.023} \approx 1.3$  

$p$-value ≈ 0.095. **Fail to reject** at $\alpha=0.05$. Evidence isn’t strong enough yet.

---

## 2.3 Confidence Intervals — Bounds on Uncertainty

### 🎯 Intuition First

Instead of a single best guess (point estimate), you give a **range** where the true parameter likely lies.  

Example: "Average order value is $52, give or take $8 (95% confidence)."

### 📐 Formal Definition

> **Confidence Interval**: For repeated sampling at $(1-\alpha)\%$ confidence, the interval captures the true parameter $(1-\alpha)\%$ of the time.

**Formula (σ known)**:
$$\bar{x} \pm Z_{\alpha/2} \cdot \frac{\sigma}{\sqrt{n}}$$

**Formula (σ unknown)**:
$$\bar{x} \pm t_{\alpha/2, n-1} \cdot \frac{s}{\sqrt{n}}$$

### 🔑 Interpreting CIs Correctly

| Misinterpretation | Correct Interpretation |  
|-------------------|----------------------|  
| "95% probability parameter lies in interval" | "95% of intervals from repeated sampling will contain true parameter" |  
| "CI tells you where most data points lie" | No! That’s the *prediction interval* |  

### 🎯 Example: Order Value CI

Sample: n=30, $\bar{x}=52$, $s=12$.  
$t_{0.025, 29} \approx 2.045$.  
CI = $52 \pm 2.045 \cdot \frac{12}{\sqrt{30}} = 52 \pm 4.45 = [47.55, 56.45]$.  

"I’m 95% confident the true mean order value lies between $47.55 and $56.45."

---

## 2.4 Confidence vs. Significance — Why Both Matter

| Concept | Focus | Metric |  
|---------|--------|-------|  
| **Statistical Significance** | Whether an effect exists | p-value (null hypothesis) |  
| **Practical Significance** | Whether the effect matters | Confidence interval width |  

### 🎯 Example: Email Campaign

A/B Test:  
- **Control**: 2.1% open rate  
- **Treatment**: 2.2% open rate  
- **p-value** = 0.03 (statistically significant!)  

But difference is **0.1%** — tiny ROI impact. Not **practically significant**.

---

## 2.5 A/B Testing — Stats Meets Business

### 🎯 Intuition

You change a button color from green to red. Does it increase clicks?  

Split traffic 50/50 → measure results → run **two-proportion z-test**.

### 🔑 Key Formulas

**Standard Error for two proportions**:
$$SE = \sqrt{\hat{p}_{pooled} (1 - \hat{p}_{pooled}) \left(\frac{1}{n_1} + \frac{1}{n_2}\right)}$$

where $\hat{p}_{pooled} = \frac{x_1 + x_2}{n_1 + n_2}$

**Minimum Detectable Effect (MDE)**: The smallest change worth detecting. Guides sample size.

### 🎯 Example

- **Variant A**: n=1000, conversions=110 (11%)  
- **Variant B**: n=1000, conversions=130 (13%)  

$\hat{p}_{pooled} = \frac{110+130}{2000} = 0.12$  
$SE = \sqrt{0.12(0.88)(\frac{2}{1000})} \approx 0.014$

$Z = \frac{0.13 - 0.11}{0.014} \approx 1.43$

**p-value** ≈ 0.079 → **not statistically significant** at 5% level.

---

## 2.6 Summary Cheatsheet

| Concept | Formula | Rule of Thumb |  
|---------|---------|---------------|  
| **Hypothesis Test** | $t = \frac{\bar{x} - \mu}{s/\sqrt{n}}$ | Large $t$ → reject $H_0$ |  
| **p-value** | $P(>|t_{obs}|)$ | <0.05 usually significant |  
| **Confidence Interval** | $\bar{x} \pm t_{\alpha/2} \cdot s/\sqrt{n}$ | Wider for small samples/high confidence |  
| **A/B Test SE** | $\sqrt{\hat{p}(1-\hat{p})(1/n_1 + 1/n_2)}$ | Use pooled $\hat{p}$ for null case |  

---

## 🎯 Practice Problems

1. **Hypothesis Test**: Sample of 25 values has mean $\bar{x}=100$, SD=$s=15$. Test $H_0: \mu=95$ at $\alpha=0.01$.  
   - *Solution*: $t = (100-95)/(15/\sqrt{25}) = 1.67$. $t_{0.005, 24} \approx 2.794$. Fail to reject.  

2. **CI Interpretation**: 90% CI for churn rate is [0.11, 0.19]. True churn likely 11–19%?  
   - *Answer*: If we repeated this 100 times, ~90 of the intervals would contain true churn.  

3. **A/B Testing**: To detect 5% lift with baseline 10% at 80% power / 5% significance, what’s minimum sample size? (Hint: Use power calculator or rule-of-thumb.)  
   - *Answer*: ~1,250 per group. (Use Python `statsmodels.stats.power.NormalIndPower().solve_power(...)`)

---

*Next: **Chapter 3: Supervised Learning — Linear Regression (Simple/Multiple), Isotonic Regression, Error Metrics** with code examples.*