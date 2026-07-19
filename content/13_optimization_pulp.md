# Chapter 13: Optimization with PuLP — MILP in Practice

> "Optimization is choosing the best option under constraints." — Adapted

At Gojek you allocated discounts to 20M+ users under cost/revenue guardrails. That is **Mixed Integer Linear Programming (MILP)**. This chapter explains it from scratch using **PuLP** (Python).

---

## 13.1 Intuition First

You have \$1000 to spend on discounts across 3 user segments. Each segment responds differently (more discount → more bookings → more GTV). You want to **maximize total GTV** without exceeding budget and without giving any single user >50% discount.

Optimization = **maximize objective, subject to constraints.**

---

## 13.2 Components of an Optimization Problem

| Component | Meaning | Example |
|-----------|---------|---------|
| **Decision variables** | What you choose | discount per user $d_i$ |
| **Objective** | What to maximize/minimize | total GTV = $\sum g_i(d_i)$ |
| **Constraints** | Limits | $\sum \text{cost}_i \le \text{budget}$; $0 \le d_i \le 0.5$ |
| **Type** | Variable domain | Continuous, Integer, Binary |

**MILP** = Linear objective + linear constraints, with some variables integer/binary (the "Mixed Integer" part).

### 🔄 Visual: the optimization loop (your Gojek discount allocator)

```mermaid
flowchart TD
    D["Define decision vars\nd_i = discount per user"] --> OBJ["Set objective\nmax total GTV = sum g_i(d_i)"]
    OBJ --> CON["Add constraints\ncost <= budget; d_i in [0, 0.5]"]
    CON --> SOLVE["Solve (PuLP / CBC)"]
    SOLVE --> CHK{"Feasible &\nwithin time?"}
    CHK -->|No| TUNE["Relax / tighten constraints\nor reduce segments"]
    CHK -->|Yes| OUT["Allocations d_i"]
    TUNE --> SOLVE
    style OBJ fill:#efe,stroke:#8a8
    style SOLVE fill:#eef,stroke:#88a
    style OUT fill:#fee,stroke:#a88
```

**Read it as**: variables → objective → constraints → solver → check; if the solver can't finish or is infeasible, adjust and re-solve.

---

## 13.3 Why Linear?

Linear functions are **convex** → solvers find the global optimum efficiently. If relationships were non-linear (e.g., $d_i^2$), it becomes much harder (NLP). Your discount-response used **Isotonic Regression** to estimate the linear-ish response, then optimized linearly.

---

## 13.4 PuLP — Minimal Example

**Problem**: Maximize $3x + 2y$ subject to $x + y \le 4$, $x \le 2$, $y \le 3$, $x,y \ge 0$.

```python
import pulp

prob = pulp.LpProblem("simple_max", pulp.LpMaximize)

x = pulp.LpVariable('x', lowBound=0)
y = pulp.LpVariable('y', lowBound=0)

prob += 3*x + 2*y, "objective"
prob += x + y <= 4
prob += x <= 2
prob += y <= 3

prob.solve(pulp.PULP_CBC_CMD(msg=False))
print(pulp.value(x), pulp.value(y), pulp.value(prob.objective))
# Optimal: x=2, y=2 → objective = 10
```

### 🔑 Dry Run

Objective coefficients: x worth 3, y worth 2. Constraint x+y≤4, x≤2.
- Best: set x as high as possible (x=2, worth 3 each) → 2×3=6, remaining y=2 (worth 2 each) → 4. Total 10. ✓

---

## 13.5 Binary & Integer Variables

```python
# Warehouse open/close decision
open_w = pulp.LpVariable.dicts('open',
    warehouses, cat='Binary')
# Number of trucks (integer)
trucks = pulp.LpVariable.dicts('trucks',
    routes, lowBound=0, cat='Integer')
```

**Big-M trick** (link binary to continuous):
`served[i] <= M * open_w[i]` → if warehouse closed (0), served forced to 0.

---

## 13.6 Gojek Discount Allocation — Full Sketch

```python
import pulp

users = list(range(N))                 # 20M users (in practice, batched)
discount = pulp.LpVariable.dicts('d', users, lowBound=0, upBound=0.5)

# Response curve: predicted booking prob from isotonic model
def gtv(u, d): return resp_model.predict(u, d) * value_per_booking

prob = pulp.LpProblem("discount_alloc", pulp.LpMaximize)
prob += pulp.lpSum(gtv(u, discount[u]) for u in users), "total_gtv"

# Guardrails
prob += pulp.lpSum(cost(u, discount[u]) for u in users) <= BUDGET
prob += pulp.lpSum(gtv(u, discount[u]) for u in users) >= MIN_GTV

prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=300))
```

**Key interview points**:
- 20M variables → solve in **batches/segments**, not one giant model.
- Response estimated offline via **isotonic regression** (monotonic guarantee).
- Constraints = business guardrails (Cost-to-GTV, max discount).
- Solver = CBC (default) or commercial (Gurobi/CPLEX) for scale.

---

## 13.7 Offline Policy Evaluation (OPE) — Bonus

Before launching, you simulated counterfactuals:

| Method | Idea |
|--------|------|
| **Rejection Sampling** | Weight by action probability ratio |
| **IPS** | Inverse propensity scoring — correct for bias |
| **DR (Doubly Robust)** | Combine model + IPS — lower variance |

Reduces experimentation risk (you don't have to A/B test every strategy live).

---

## 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "MILP vs LP?" | MILP has integer/binary vars → NP-hard but solvers handle moderate sizes |
| "Why PuLP?" | Pure-Python, readable, CBC backend; swap solver for Gurobi |
| "Scaling to 20M?" | Segment/batch; precompute response; time-limited solve |
| "Constraints meaning?" | Business guardrails (budget, fairness, caps) |

---

## 🎯 Practice

1. Max $5x+4y$ s.t. $2x+y\le 10, x+2y\le 10, x,y\ge0$. Solve intuitively.
   - *Answer*: Try corner points: (0,5)→20; (5,0)→25; (10/3,10/3)→30. Optimal ≈ (3.33,3.33), obj 30.

2. Binary var to enforce "if warehouse closed, no shipments"?
   - *Answer*: `shipped[i] <= M * open[i]` with open Binary.

3. Why not just greedily allocate discount?
   - *Answer*: Greedy ignores global constraints (budget) and interaction effects; MILP finds global optimum.

---

*Build system (Pandoc → PDF/EPUB/DOCX) setup follows next.*