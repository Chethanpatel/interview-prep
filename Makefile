# Makefile — Build the interview-prep book to PDF / EPUB / DOCX
# Author: Chethan Patel
# Usage:
#   make assets    -> render Mermaid blocks in content/*.md -> PNG + build_src/*.md
#   make epub      -> builds build/book.epub   (no LaTeX needed)
#   make docx      -> builds build/book.docx   (no LaTeX needed)
#   make pdf       -> builds build/book.pdf    (needs: sudo apt install texlive-xetex)
#   make all       -> assets + epub + docx + pdf
#   make clean     -> remove build/ and build_src/

PANDOC  := pandoc
META    := metadata.yaml
TITLE   := title.md
OUTDIR  := build

# PDF engine: prefer Tectonic (single self-contained binary, no sudo/TeXLive).
# Set TECTONIC to the binary path; falls back to xelatex if you install TeXLive.
TECTONIC ?= $(shell command -v tectonic 2>/dev/null || echo ~/bin/tectonic)

# Source chapters (editable, GitHub-renderable Mermaid)
SRC_CHAPTERS := \
	content/01_mathematical_foundations.md \
	content/02_statistical_concepts.md \
	content/03_supervised_regression.md \
	content/04_supervised_classification.md \
	content/05_ensemble_methods.md \
	content/06_model_evaluation.md \
	content/07_dimensionality_reduction.md \
	content/08_neural_networks.md \
	content/09_genai_transformers.md \
	content/10_sql_masterclass.md \
	content/11_top25_sql_questions.md \
	content/12_kmeans_clustering.md \
	content/13_optimization_pulp.md \
	content/14_isotonic_deepdive.md \
	content/15_xgboost_deepdive.md

# Rendered chapters (Mermaid -> images), produced by `make assets`
BUILD_CHAPTERS := $(patsubst content/%.md,build_src/%.md,$(SRC_CHAPTERS))

INPUTS := $(TITLE) $(BUILD_CHAPTERS)

# Common options
COMMON := -f markdown+tex_math_single_backslash+tex_math_double_backslash \
	--metadata-file=$(META) \
	--resource-path=. \
	--toc --toc-depth=2 \
	--number-sections \
	--standalone

all: assets epub docx

assets:
	@python3 tools/render_mermaid.py

epub: assets
	@mkdir -p $(OUTDIR)
	$(PANDOC) $(INPUTS) $(COMMON) --mathml -o $(OUTDIR)/book.epub

docx: assets
	@mkdir -p $(OUTDIR)
	$(PANDOC) $(INPUTS) $(COMMON) -o $(OUTDIR)/book.docx

pdf: assets
	@mkdir -p $(OUTDIR)
	$(PANDOC) $(INPUTS) $(COMMON) \
		--pdf-engine=$(TECTONIC) \
		-V geometry:margin=1in \
		-V fontsize=11pt \
		-o $(OUTDIR)/book.pdf

clean:
	rm -rf $(OUTDIR) build_src

.PHONY: all assets epub docx pdf clean
