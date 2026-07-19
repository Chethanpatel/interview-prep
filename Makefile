# Makefile — Build the interview-prep book to PDF / EPUB / DOCX
# Author: Chethan Patel
# Usage:
#   make epub      -> builds book.epub
#   make docx      -> builds book.docx
#   make pdf       -> builds book.pdf  (requires a LaTeX engine: xelatex/pdflatex)
#   make all       -> epub + docx + pdf
#   make clean     -> remove generated files

PANDOC  := pandoc
META    := metadata.yaml
TITLE   := title.md
OUTDIR  := build

# Chapter order (must match the book's narrative)
CHAPTERS := \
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
	content/13_optimization_pulp.md

INPUTS := $(TITLE) $(CHAPTERS)

# Common options
COMMON := -f markdown+tex_math_single_backslash+tex_math_double_backslash \
	--metadata-file=$(META) \
	--toc --toc-depth=2 \
	--number-sections \
	--standalone

all: epub docx pdf

epub:
	@mkdir -p $(OUTDIR)
	$(PANDOC) $(INPUTS) $(COMMON) --mathml -o $(OUTDIR)/book.epub

docx:
	@mkdir -p $(OUTDIR)
	$(PANDOC) $(INPUTS) $(COMMON) -o $(OUTDIR)/book.docx

pdf:
	@mkdir -p $(OUTDIR)
	$(PANDOC) $(INPUTS) $(COMMON) \
		--pdf-engine=xelatex \
		-V geometry:margin=1in \
		-V fontsize=11pt \
		-o $(OUTDIR)/book.pdf

clean:
	rm -rf $(OUTDIR)

.PHONY: all epub docx pdf clean
