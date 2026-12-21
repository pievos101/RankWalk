PYTHON ?= python3
.PHONY: all figures
all:
	cd latex && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build RankWalk.tex
	cp build/RankWalk.pdf RankWalk.pdf
	cd latex && zip -q -X -9 -FS ../RankWalk-LaTeX.zip RankWalk.tex Supplement.tex clinical_rows.tex simulation_rows.tex acmart.cls bibliography.bib Figures/*.pdf Makefile

figures:
	cd .. && $(PYTHON) evaluation/comparison/compare.py
	cd .. && R --slave --vanilla -f evaluation/comparison/plots.R
	cd .. && $(PYTHON) evaluation/comparison/architecture.py
