# RankWalk in the OUP General Template

Open **RankWalk-OUP.tex** as the main document and compile with pdfLaTeX and BibTeX. Overleaf users can upload the ZIP as a project and select this main document. The main text and references occupy pages 1–9. The Supplementary Material on pages 10–11 describes the simulation models and illustrates the generated trajectories. The clinical cohorts and both simulation sensitivity analyses are in the main text.

The [clinical reproduction guide](https://github.com/pievos101/RankWalk/tree/rankwalk-v2/evaluation/comparison#dtw-repeatability-in-the-oup-edition) documents the ten deterministic DTW clustering runs per cohort for Table 2.

For a local build with a full TeX Live installation, run this command from the extracted directory.

```sh
latexmk -pdf -interaction=nonstopmode -halt-on-error RankWalk-OUP.tex
```

On Debian, include the TeX Live science and LaTeX extra collections for the packages loaded by the OUP class.

The manuscript uses the supplied OUP class v1.5 with the contemporary large layout and the numbered oup-plain bibliography style. The 2026 date identifies the manuscript year. Journal and publication metadata are unassigned.

The class and bibliography styles are unmodified. OUP-support contains the original template example, sample references, documentation and license information. These files are for reference only. The RankWalk article uses bibliography.bib, Supplement.tex, the two result tables and Figures/.
