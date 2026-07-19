# Chapter 9: Generative AI & Transformers — From Tokens to Agents

> "An LLM is a prediction machine that learned the statistical structure of human language." — Adapted

This chapter builds from the absolute basics: how a language model works, the Transformer that powers modern AI, and the agentic systems built on top.

---

## 9.1 How an LLM Works — From Words to Numbers

### 🎯 Intuition First

An LLM is a giant next-word predictor. Given "The cat sat on the ___", it assigns probabilities to every possible next word ("mat", "floor", "roof"…) and picks the likely one. It does this one token at a time, feeding its output back in.

### 📐 Step-by-Step Pipeline

1. **Tokenization**: Text → tokens (subword pieces). "unhappiness" → ["un", "happi", "ness"].
2. **Embedding**: Each token → dense vector (captures meaning). Similar words → nearby vectors.
3. **Positional Encoding**: Add position info (transformers have no inherent order).
4. **Transformer Blocks**: Process all tokens with self-attention.
5. **Output Head**: Maps final hidden state → vocabulary probabilities (softmax).
6. **Sampling**: Pick next token (greedy / top-k / top-p / temperature).

### 🔑 Tokenization Example

| Text | Tokens (simplified) |
|------|---------------------|
| "data" | ["data"] |
| "science" | ["sci", "ence"] |
| "data science" | ["data", "sci", "ence"] |

Vocabulary size often 32k–256k (e.g., GPT-2: 50,257).

### 🔑 Embeddings

Word2Vec intuition: "king" − "man" + "woman" ≈ "queen". Embeddings place semantic neighbors close in vector space.

---

## 9.2 The Transformer Architecture — Attention Is All You Need

### 🎯 Intuition First

Old models (RNNs) read words one by one — slow and forgetful. The Transformer reads **all words at once** and lets each word "look at" every other word via **self-attention** to understand context. "It" in a sentence resolves by attending to the right noun.

### 📐 Formal Definition: Scaled Dot-Product Attention

$$\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

- **Q (Query)**: "What am I looking for?"
- **K (Key)**: "What do I offer?"
- **V (Value)**: "What I actually contain"
- $d_k$ = key dimension (scaling prevents huge dot products → soft softmax)

### 🔑 Multi-Head Attention

Run attention in **parallel** across $h$ heads, each learning different relationships (syntax, coreference, semantics), then concatenate:

### 🔄 Visual: Scaled Dot-Product Attention in one picture

```mermaid
flowchart LR
    IN["Input tokens"] --> EMB["Embeddings + Positional"]
    EMB --> Q["Q = Wq·x"]
    EMB --> K["K = Wk·x"]
    EMB --> V["V = Wv·x"]
    Q --> SCORE["Scores = Q·K^T / sqrt(d_k)"]
    SCORE --> SM["Softmax -> weights"]
    SM --> OUT["Output = weights · V"]
    V --> OUT
    style SCORE fill:#efe,stroke:#8a8
    style SM fill:#fee,stroke:#a88
    style OUT fill:#eef,stroke:#88a
```

**Read it as**: each token asks "what should I pay attention to?" via Q matching K; softmax turns matches into weights; the output is a weighted blend of the V vectors.

$$\text{MultiHead}(Q,K,V) = \text{Concat}(head_1,...,head_h)W^O$$

### 🔑 Encoder-Decoder (Original Transformer)

| Block | Role |
|-------|------|
| **Encoder** | Reads input (e.g., source sentence), builds representations |
| **Decoder** | Generates output, attends to encoder + previous outputs (masked) |
| **Feed-Forward** | Position-wise MLP after attention |
| **Residual + LayerNorm** | Stabilizes deep stacks |

### 🔑 Masked Self-Attention (Decoder)

Future tokens are masked (set to −∞ before softmax) so the model predicts token $t$ using only tokens $1..t$ — essential for autoregressive generation.

---

## 9.3 Modern AI System Stack

| Layer | Examples | Purpose |
|-------|----------|---------|
| **Foundation Model** | GPT, LLaMA, Claude | Base capability |
| **Fine-tuning / PEFT** | LoRA, QLoRA | Adapt cheaply |
| **RAG (Retrieval)** | Vector DB + search | Inject external knowledge |
| **Orchestration** | LangChain, LlamaIndex | Chain calls/tools |
| **Agents** | Tool-use loops | Autonomous multi-step tasks |
| **Guardrails** | Moderation, validators | Safety |

---

## 9.4 Agents vs. Agentic AI — The Difference

### 🎯 Intuition First

- **An Agent** = a single program that perceives, decides, and acts (e.g., a bot that answers FAQs using a fixed script). It's a *thing*.
- **Agentic AI** = a *system/paradigm* where multiple agents (or one agent in a loop) exhibit **goal-driven, autonomous, adaptive behavior** — planning, using tools, reflecting, and iterating without step-by-step human scripting. It's about the *property* of agency.

### 📐 Formal Distinction

| Aspect | **Agent** | **Agentic AI** |
|--------|-----------|----------------|
| Definition | An entity with perception→reasoning→action loop | A system exhibiting autonomous, goal-seeking agency |
| Scope | One component | The whole behavior/system |
| Autonomy | May be narrow/scripted | Self-directed, multi-step planning |
| Tool use | Optional | Core (calls APIs, code, search) |
| Example | Rule-based chatbot | Multi-agent research assistant that plans, searches, writes, critiques |

**Mnemonic**: Agent = **noun** (the worker). Agentic = **adjective** (the autonomous quality of the system).

---

## 9.5 Agentic Frameworks & Chain-of-Thought

### 🎯 Chain-of-Thought (CoT)

Instead of answering directly, the model is prompted to "think step by step." This dramatically improves reasoning on math/logic tasks.

**Example**:
- Direct: "17 × 24 = ?" → may guess.
- CoT: "17×20=340, 17×4=68, 340+68=408" → correct.

### 🔑 ReAct (Reason + Act)

Interleaves **thinking** (reasoning traces) with **acting** (tool calls):

```
Thought: I need today's weather.
Action: search("weather Bengaluru")
Observation: 28°C, rainy
Thought: Now I can answer.
Answer: It's 28°C and rainy...
```

### 🔑 Agentic Loop Components

| Component | Role |
|-----------|------|
| **Planner** | Breaks goal into subtasks |
| **Memory** | Short-term (context) + long-term (vector store) |
| **Tools** | Calculator, search, code exec, APIs |
| **Critic/Reflector** | Checks output, retries |

### 🔑 Popular Frameworks

| Framework | Style |
|-----------|-------|
| **LangChain** | Composable chains, many integrations |
| **AutoGen** | Multi-agent conversation |
| **CrewAI** | Role-based agent crews |
| **LlamaIndex** | Data/RAG-centric |

---

## 9.6 Limitations & Evaluation

| Issue | Note |
|-------|------|
| **Hallucination** | Confident but false; mitigate with RAG + citations |
| **Context window** | Finite memory; use summarization |
| **Cost/latency** | Tokens cost money/time |
| **Eval** | BLEU/ROUGE weak; use LLM-as-judge, task success rate |

### 🎯 Interview Cheatsheet

| Question | Answer |
|----------|--------|
| "Transformer vs RNN?" | Parallel, attention-based; RNN sequential, forgetful |
| "Why scale by √d_k?" | Prevent dot-product magnitudes from saturating softmax |
| "Agent vs Agentic AI?" | Agent = component; Agentic = autonomous system behavior |
| "RAG purpose?" | Inject fresh/external knowledge, reduce hallucination |
| "LoRA?" | Low-rank adaptation — fine-tune small matrices, not all weights |

---

## 🎯 Practice Problems

1. Attention: Q·K^T for two tokens gives [3, 1]. After softmax with √d_k=1?
   - *Answer*: softmax([3,1]) = [e³/(e³+e¹), e¹/(e³+e¹)] ≈ [0.88, 0.12].

2. Why mask future tokens in decoder?
   - *Answer*: Prevent cheating — model must predict using only past context.

3. Difference between agent and agentic AI in one line?
   - *Answer*: Agent is the worker; agentic AI is the autonomous, goal-driven system it operates within.

---

*Next: **Chapter 10: The SQL Masterclass** — Joins, Window Functions, GROUP BY/HAVING, CTEs.*