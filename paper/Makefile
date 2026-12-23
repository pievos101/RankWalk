PYTHON ?= python3
MAIN = RankWalk-OUP
.PHONY: all figures
all:
	$(MAKE) -C latex OUTDIR=../build
	cp build/$(MAIN).pdf $(MAIN).pdf
	cd latex && zip -q -X -9 -FS ../$(MAIN)-LaTeX.zip $(MAIN).tex Supplement.tex clinical_rows.tex simulation_rows.tex bibliography.bib Figures/*.pdf Makefile README.md oup-authoring-template.cls oup-*.bst OUP-support/README OUP-support/manifest.txt OUP-support/*.tex OUP-support/*.bib OUP-support/doc/*.tex OUP-support/doc/*.pdf

figures:
	cd .. && $(PYTHON) evaluation/comparison/compare.py
	cd .. && R --slave --vanilla -f evaluation/comparison/plots.R
	cd .. && $(PYTHON) evaluation/comparison/architecture.py
