LATEX = /apps/texlive/2024/bin/x86_64-linux/pdflatex
BIBTEX = /apps/texlive/2024/bin/x86_64-linux/bibtex

# Single source of truth: regenerate every paper quantity (macros.tex + the
# auto-generated tables) from the committed experiment artifacts in ../results/
# before each compile, so a stale or hand-edited number cannot survive a build.
# path is relative to repo root (the recipe cd's to .. before running)
PYTHON = .venv/bin/python
SSOT_SRC = ../src/build_paper_macros.py
GENERATED = macros.tex tab_matched.tex \
            tab_layerstats_mbert.tex tab_layerstats_xlmr.tex \
            tab_layerstats_llama3.tex tab_layerstats_aya.tex

all: main.pdf

# macros + tables are derived; rebuild them whenever the builder or its data
# (the results CSVs/JSONL) change.
$(GENERATED): $(SSOT_SRC) $(wildcard ../results/*.csv) $(wildcard ../results/*.jsonl) $(wildcard ../results/*_summary.json)
	cd .. && $(PYTHON) src/build_paper_macros.py

macros: $(GENERATED)

# pre-submission guard: fail if main.tex contains any unsourced decimal literal
# that is not a \val macro, whitelisted, or a tracked known-TODO.
audit:
	cd .. && $(PYTHON) src/build_paper_macros.py --audit

main.pdf: main.tex references.bib $(GENERATED)
	$(LATEX) -interaction=nonstopmode main.tex
	$(BIBTEX) main
	$(LATEX) -interaction=nonstopmode main.tex
	$(LATEX) -interaction=nonstopmode main.tex

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc main.pdf

# clean also the generated SSOT artifacts (they are reproducible from results/)
distclean: clean
	rm -f $(GENERATED)

.PHONY: all clean distclean macros audit
