# Data Science Interview Preparation

A clean, book-style study companion to crack data science interviews — written
**intuition-first**, with formal definitions, worked examples, dry runs, and the
25 SQL questions that repeat the most.

**Author:** Chethan Patel

---

## 📚 Chapters

| # | File | Topic |
|---|------|-------|
| 1 | `content/01_mathematical_foundations.md` | CLT, Probability, Mean/Variance, Normal Distribution |
| 2 | `content/02_statistical_concepts.md` | Hypothesis Testing, p-values, Confidence Intervals |
| 3 | `content/03_supervised_regression.md` | Linear & Isotonic Regression, Error Metrics |
| 4 | `content/04_supervised_classification.md` | Logistic Regression, Decision Trees, KNN |
| 5 | `content/05_ensemble_methods.md` | Bagging vs Boosting, Random Forest, XGBoost, LightGBM |
| 6 | `content/06_model_evaluation.md` | Confusion Matrix, ROC-AUC, Bias-Variance |
| 7 | `content/07_dimensionality_reduction.md` | PCA, Eigenvalues/Eigenvectors |
| 8 | `content/08_neural_networks.md` | Neurons, Gradient Descent, Backpropagation |
| 9 | `content/09_genai_transformers.md` | LLMs, Transformers, Agents vs Agentic AI |
| 10 | `content/10_sql_masterclass.md` | Joins, Window Functions, CTEs |
| 11 | `content/11_top25_sql_questions.md` | Top 25 repeated SQL questions |
| 12 | `content/12_kmeans_clustering.md` | K-Means (Unsupervised) |
| 13 | `content/13_optimization_pulp.md` | PuLP / MILP Optimization (Gojek use case) |

---

## 🛠️ Build System (Markdown → PDF / EPUB / DOCX)

Powered by [Pandoc](https://pandoc.org/). The `Makefile` assembles `title.md` +
all chapters in order and applies the metadata (`metadata.yaml`, Author: Chethan Patel).

### Prerequisites
```bash
# Pandoc (already present on this WSL)
sudo apt update && sudo apt install -y pandoc

# For PDF output only — a LaTeX engine:
sudo apt install -y texlive-xetex        # or texlive-latex-base + texlive-fonts-recommended
```

### Build commands
```bash
make epub      # -> build/book.epub   (no extra deps; math via MathML)
make docx      # -> build/book.docx   (no extra deps; math via OMML)
make pdf       # -> build/book.pdf    (needs a LaTeX engine installed)
make all       # epub + docx + pdf
make clean     # remove build/
```

### How it works
- `COMMON` flags: `-f markdown+tex_math_single_backslash+tex_math_double_backslash`
  so inline `\(...\)` and display `\[...\]` math parse correctly.
- `--number-sections --toc` gives an auto numbered book with a table of contents.
- EPUB uses `--mathml` so formulas render in e-readers (Apple Books, Calibre).
- DOCX math becomes native Office Math (OMML) — editable in Word.

---

## 🔄 Daily workflow
1. Edit any `.md` file under `content/`.
2. `make epub docx` (or `make all`).
3. Review `build/book.epub` / `build/book.docx` / `build/book.pdf`.
4. Commit & push.

---

## 📦 Repo layout
```
interview-prep/
├── Makefile
├── metadata.yaml          # title, author, etc.
├── title.md               # cover / table of contents
├── content/               # one file per chapter
│   └── 01_..13_*.md
├── build/                 # generated outputs (gitignored)
└── README.md
```
