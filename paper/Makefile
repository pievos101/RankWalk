.PHONY: all
all:
	cd latex && latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../build RankWalk.tex
	cp build/RankWalk.pdf RankWalk.pdf
	cd latex && zip -q -X -9 ../RankWalk-LaTeX.zip RankWalk.tex clinical_rows.tex simulation_rows.tex acmart.cls bibliography.bib Figures/*.pdf Figures/*.png Makefile
