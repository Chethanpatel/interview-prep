# Chapter 8: Neural Networks & Deep Learning

> "A neural network is a correction of childlike assumptions, repeated a thousand times." — Adapted

Neural networks learn complex patterns by stacking simple units. This chapter covers neurons, activation functions, **Gradient Descent**, **Backpropagation**, and loss functions.

---

## 8.1 The Neuron — Building Block

### 🎯 Intuition First

A biological neuron takes signals from many neighbors, sums them, and if the total passes a threshold, fires. An artificial neuron does the same math: **weighted sum + bias, passed through a non-linear function**.

### 📐 Formal Definition

$$z = \sum_{i=1}^n w_i x_i + b = \mathbf{w}^T\mathbf{x} + b$$

$$a = \sigma(z)$$

- $x_i$ = inputs, $w_i$ = weights, $b$ = bias
- $\sigma$ = activation function (non-linearity)
- $a$ = activation (output of neuron)

A layer = many neurons computed in parallel → matrix multiply $\mathbf{a}^{(l)} = \sigma(\mathbf{W}^{(l)}\mathbf{a}^{(l-1)} + \mathbf{b}^{(l)})$.

---

## 8.2 Activation Functions — Why Non-Linearity Matters

### 🎯 Intuition

If you stack only linear layers, the whole network collapses into one linear function (no matter how deep). Non-linear activations let networks learn curves, boundaries, and hierarchies.

| Function | Formula | Range | Pros / Cons |
|----------|---------|-------|-------------|
| **Sigmoid** | $\frac{1}{1+e^{-z}}$ | (0,1) | Smooth; vanishing gradients for large \|z\| |
| **Tanh** | $\frac{e^z-e^{-z}}{e^z+e^{-z}}$ | (−1,1) | Zero-centered; still vanishes at extremes |
| **ReLU** | $\max(0,z)$ | [0,∞) | Fast, no saturate positive; "dying ReLU" |
| **Leaky ReLU** | $\max(\alpha z, z)$ | (−∞,∞) | Fixes dying ReLU |
| **Softmax** | $\frac{e^{z_i}}{\sum e^{z_j}}$ | (0,1), sums to 1 | Multi-class probabilities |

### 🔑 Vanishing Gradient Problem

Sigmoid/tanh saturate → derivative ≈ 0 → early layers learn almost nothing in deep nets. **ReLU** largely solves this (positive side has derivative 1).

---

## 8.3 Loss Functions — What We Minimize

| Task | Loss | Formula |
|------|------|---------|
| Regression | MSE | $\frac{1}{n}\sum(y_i-\hat{y}_i)^2$ |
| Regression | MAE | $\frac{1}{n}\sum|y_i-\hat{y}_i|$ |
| Binary cls | Binary Cross-Entropy | $-\frac{1}{n}\sum[y\ln\hat{p}+(1-y)\ln(1-\hat{p})]$ |
| Multi cls | Categorical CE | $-\sum y_k \ln \hat{p}_k$ |

---

## 8.4 Gradient Descent — Walking Down the Hill

### 🎯 Intuition First

You're blindfolded on a foggy mountain and want to reach the bottom. You feel the slope under your feet and take a small step **downhill**. Repeat. That's gradient descent: iteratively step opposite the gradient of the loss.

### 📐 Formal Definition

Parameters $\theta$ updated as:

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta J(\theta_t)$$

- $\eta$ = learning rate (step size)
- $\nabla_\theta J$ = gradient (direction of steepest **increase**) → we go opposite

### 🔑 Variants

| Variant | Description |
|---------|-------------|
| **Batch GD** | Uses all data per step — stable but slow |
| **SGD** | One sample per step — noisy, fast, escapes local minima |
| **Mini-batch GD** | Small batch (32/64) — best of both (default) |
| **Momentum** | Adds velocity term → faster through valleys |
| **Adam** | Adaptive per-parameter lr + momentum (most popular) |

### 🔑 Learning Rate Pitfalls

| Problem | Symptom | Fix |
|---------|---------|-----|
| η too small | Crawls, may stall | Increase η |
| η too large | Diverges / oscillates | Decrease η |
| Adaptive (Adam) | Usually robust | Default lr 1e-3–1e-4 |

### 🎯 Dry Run (1 parameter)

Loss $J(\theta) = (\theta - 3)^2$. Gradient $\nabla J = 2(\theta-3)$. Start $\theta_0=0, \eta=0.1$.

| Step | θ | ∇J | Update |
|------|---|----|--------|
| 0 | 0 | -6 | 0 - 0.1(-6) = 0.6 |
| 1 | 0.6 | -4.8 | 0.6+0.48 = 1.08 |
| 2 | 1.08 | -3.84 | 1.08+0.384 = 1.464 |
| ... | ... | ... | approaches 3 ✓ |

Converges to minimum at $\theta=3$.

---

## 8.5 Backpropagation — Efficient Gradient Computation

### 🎯 Intuition First

Training a network means assigning **blame** for the error to every weight. Backprop flows the error backward from output to input, applying the **chain rule** layer by layer, so each weight gets the gradient of the loss w.r.t. itself.

### 📐 Formal Definition (Chain Rule)

For a weight $w^{(l)}_{ij}$ connecting layer $l-1$ to $l$:

$$\frac{\partial J}{\partial w^{(l)}_{ij}} = \frac{\partial J}{\partial z^{(l)}_j} \cdot \frac{\partial z^{(l)}_j}{\partial w^{(l)}_{ij}}$$

where the **error signal** propagates:

$$\delta^{(l)} = \frac{\partial J}{\partial z^{(l)}} = \left((\mathbf{W}^{(l+1)})^T \delta^{(l+1)}\right) \odot \sigma'(z^{(l)})$$

And:

$$\frac{\partial J}{\partial w^{(l)}_{ij}} = \delta^{(l)}_j \cdot a^{(l-1)}_i$$

### 🔑 Backprop Algorithm (Forward then Backward)

1. **Forward pass**: compute activations layer by layer, store $z^{(l)}, a^{(l)}$.
2. **Output error**: $\delta^{(L)} = \nabla_a J \odot \sigma'(z^{(L)})$.
3. **Backward pass**: for $l=L-1$ down to 1: $\delta^{(l)} = ((\mathbf{W}^{(l+1)})^T\delta^{(l+1)}) \odot \sigma'(z^{(l)})$.
4. **Gradients**: $\frac{\partial J}{\partial \mathbf{W}^{(l)}} = \delta^{(l)} (a^{(l-1)})^T$, $\frac{\partial J}{\partial \mathbf{b}^{(l)}} = \delta^{(l)}$.
5. **Update**: $\mathbf{W} \leftarrow \mathbf{W} - \eta \nabla \mathbf{W}$.

### 🎯 Tiny Dry Run (2→1 network, MSE)

Network: input $x=2$, weight $w=0.5$, no bias, target $y=1$. Linear activation (for simplicity), loss $J=\frac{1}{2}(\hat{y}-y)^2$.

Forward: $\hat{y} = w \cdot x = 0.5 \times 2 = 1.0$.

Loss: $J = 0.5(1.0-1)^2 = 0$. (Lucky! But let's perturb: target y=3.)

Redo with $y=3$: $\hat{y}=1.0$, $J=0.5(1-3)^2 = 2.0$.

Backward: $\frac{\partial J}{\partial \hat{y}} = (\hat{y}-y) = -2$.  
$\frac{\partial \hat{y}}{\partial w} = x = 2$.  
$\frac{\partial J}{\partial w} = -2 \times 2 = -4$.

Update (η=0.1): $w_{new} = 0.5 - 0.1(-4) = 0.5 + 0.4 = 0.9$.

New prediction: $0.9 \times 2 = 1.8$ → closer to 3 ✓. Error decreased.

---

## 8.6 Training Loop (Full Picture)

### 🔄 Visual: One training step (forward → backward → update)

```mermaid
flowchart LR
    X["Input batch X"] --> FWD["Forward pass\ncompute activations a(l)"]
    FWD --> LOSS["Loss J = L(y, y_hat)"]
    LOSS --> BWD["Backward pass\nchain rule -> gradients dJ/dW"]
    BWD --> UPD["optimizer.step()\nW <- W - eta * grad"]
    UPD --> X
    style FWD fill:#efe,stroke:#8a8
    style BWD fill:#fee,stroke:#a88
    style UPD fill:#eef,stroke:#88a
```

**Read it as**: data flows forward to compute a prediction + loss; the error flows backward to assign blame to every weight; then every weight takes one small downhill step.

```python
import torch, torch.nn as nn

model = nn.Sequential(nn.Linear(10, 64), nn.ReLU(),
                      nn.Linear(64, 1))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

for xb, yb in dataloader:
    optimizer.zero_grad()        # clear grads
    pred = model(xb)             # forward
    loss = criterion(pred, yb)   # loss
    loss.backward()              # backprop
    optimizer.step()             # gradient descent
```

---

## 8.7 Overfitting in Neural Nets & Regularization

| Technique | How |
|-----------|-----|
| **Dropout** | Randomly zero activations during training (ensemble approximation) |
| **L1/L2** | Weight decay penalty |
| **Batch Norm** | Normalize layer inputs → stable, faster |
| **Early Stopping** | Stop when val loss rises |
| **Data Augmentation** | More varied training samples |

---

## 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "Why backprop?" | Efficiently computes all gradients via chain rule (vs. finite differences) |
| "Vanishing gradient?" | Saturating activations → near-zero gradient in early layers; fix with ReLU/ResNets |
| "ReLU dying?" | Neurons stuck at 0; fix with Leaky ReLU, lower lr |
| "SGD vs Adam?" | SGD generalizes well but slow; Adam fast, adaptive, default |
| "Epoch vs batch vs step?" | Epoch = full pass; batch = subset; step = one update |

---

## 🎯 Practice Problems

1. Compute gradient of $J(w)=w^2-4w+5$ at $w=1$, η=0.1.
   - *Answer*: $J'=2w-4=-2$; $w_{new}=1-0.1(-2)=1.2$.

2. Network: x=1, w=2, y=4, linear, η=0.1. Update w.
   - *Answer*: ŷ=2, ∂J/∂ŷ=(2-4)=-2, ∂ŷ/∂w=1, grad=-2; w=2+0.2=2.2.

3. Why not use pure SGD for huge data?
   - *Answer*: Too noisy/slow per-step; mini-batch + Adam is standard.

---

*Next: **Chapter 9: Generative AI & Transformers** — How LLMs work, Transformer architecture, Agents & Chain of Thought.*