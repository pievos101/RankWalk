# Reproduce the RankWalk paper

[Paper](../../paper/RankWalk-OUP.pdf) · [LaTeX ZIP](../../paper/RankWalk-OUP-LaTeX.zip) · [Simulation table](results/simulation_summary.csv) · [Clinical results and timing control](results/clinical_summary.csv) · [Paired counts](results/paired_wins.csv)

Run the commands below from the repository root on `rankwalk-v2`. The paper calls the two-graph default **RankWalk<sub>MV</sub>** and the original graph **RankWalk<sub>SV</sub>**. In the earlier evaluation archive the name RankWalk means RankWalk<sub>SV</sub>. The consolidated CSVs use `RankWalk_MV` and `RankWalk_SV`.

## Rebuild from released scores

The ZIP includes [Supplement.tex](../../paper/latex/Supplement.tex) with the simulation mathematics, the figures, generated rows, bibliography and class file. Unzip it and run `make` inside the extracted folder to build the paper with TeX Live, BibTeX and latexmk. For the repository build, use Python 3 with Matplotlib, R with Cairo PDF support and ggplot2 (tested with 3.5.1), and zip.

```sh
make -C paper figures
make -C paper
```

[compare.py](compare.py) checks the expected method, setting and replicate keys, cohort sizes, event counts and requested cluster counts. It writes the score tables and the two LaTeX row files. Table 2 shows the seven marker-based methods. The visit schedule control remains in the clinical CSV files and the discussion. The DTW row uses the ten [repeat fits](results/oup_dtw_repeats.csv) described below. [plots.R](plots.R) uses ggplot2 for all statistical panels. [architecture.py](architecture.py) draws Figure 1 as a vector schematic. The schematic uses illustrative trajectories with selected edges. The empirical trajectory panels show replicate 1, with the first five subjects per group in gray and all subjects included in group means.

## Source of each result

- **RankWalk<sub>MV</sub> and RankWalk<sub>SV</sub>** use the [paired refits](../multiview/README.md). The first graph fit is identical within each pair. The two representations are clustered separately using the same seeds. Six settings with 50 datasets each give 600 ARIs. Clinical fits give 180 scores from 20 paired runs on PBC2, AIDS and HEART and 30 on PAQUID.
- **Simulation baselines** use the [archived per-run scores](../2026-11-09/report/data/simulation_results.csv) on the same generated datasets. The three primary settings include fPCA, DTW, kml3d, TS2Vec on observed marker sequences and VaDER with its [native mixture assignments](../2026-11-09/scripts/vader_one.py). Simulated regimes and group labels are excluded from model inputs. The irregular and shared-curve analyses compare the two graph representations only.
- **Clinical fPCA, TS2Vec, VaDER and visit times** use [archived fits](../2026-11-09/report/data/clinical_extension_results.csv) at the cohort-specific cluster count. The source keys are fPCA, TS2Vec, VaDER_native and TimeOnly. The [archive guide](../2026-11-09/README.md) documents the separate neural environments and the original input generation and fitting scripts.
- **Clinical DTW and kml3d** were added for this manuscript using the same [archived subjects and endpoints](../2026-11-09/benchmark_inputs.zip). [clinical_additions.csv](results/clinical_additions.csv) contains all 44 new fits. Only aggregate clinical results are reported.

The consolidated [simulation scores](results/simulation_runs.csv) contain 1,349 ARIs. The [clinical scores](results/clinical_runs.csv) contain 383 concordance estimates. Mean and sample SD use available fits. The heatmap entry in row A and column B is the proportion of non-tied datasets on which B beats A. We pair on replicate within setting and count absolute ARI differences up to 1e-10 as ties. Counts include both directions.

## Rerun the additional clinical methods

We used R 4.5.0 with kml3d 2.5.0, dtw 1.23-3, proxy 0.4-29, cluster 2.1.8.1 and survival 3.8-3. Use a fresh output directory for a new run. Existing per-fit files are treated as checkpoints.

```sh
export RGL_USE_NULL=TRUE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for cohort in PBC2 AIDS HEART PAQUID
do
  R --slave --vanilla -f evaluation/comparison/clinical.R --args "$cohort" build/clinical
done
python3 evaluation/comparison/compare.py --collect build/clinical
make -C paper figures
make -C paper
```

The sequence methods use 32 equally spaced points on each cohort's absolute time axis, following [real_one.py](../2026-11-09/scripts/real_one.py). We interpolate linearly with constant boundary extension, average duplicate times and substitute the cohort marker mean for a wholly missing series. Each marker is standardized across the grid and subjects. RankWalk uses overlapping windows and fPCA uses sparse PACE. The observation schedule control uses summaries of distinct visit times alone.

The archived clinical scores include one deterministic DTW fit per cohort. For kml3d we use ten redrawings per fit. Each stochastic comparator uses seeds 30001 through 30010. The paired RankWalk seeds and model settings are listed in the [paired guide](../multiview/README.md).

## DTW repeatability in the OUP edition

[Table 2 of the OUP manuscript](../../paper/RankWalk-OUP.pdf#page=8) reports the mean and between-fit standard deviation of concordance for DTW. For each cohort we computed the DTW distance matrix once and ran partitioning around medoids ten times with seeds 30001 through 30010, holding patient order fixed. The script checks that all ten assignments are identical. Each fit reproduced the original concordance and log-rank statistic. A zero standard deviation here describes deterministic clustering on one cohort. It gives no estimate of uncertainty across patients.

To reproduce the [40 aggregate DTW results](results/oup_dtw_repeats.csv), run the following from the repository root with the same R environment as above. The optional flag skips kml3d. Use a separate output directory to keep the original benchmark files unchanged.

```sh
export RGL_USE_NULL=TRUE OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for cohort in PBC2 AIDS HEART PAQUID
do
  R --slave --vanilla -f evaluation/comparison/clinical.R --args "$cohort" build/oup-dtw --dtw-repeats
done
```

## Interpretation and missing fits

All clinical methods request three groups except on HEART, where they request two. PAQUID follow-up uses age at dementia or censoring minus first observed age, restricted to positive times. Cluster ordering for concordance uses mean follow-up in the evaluation cohort. Both observation timing and censoring can influence the results. Repeated fits measure algorithm variability on the same subjects. These comparisons do not evaluate future risk.

The graph and new clinical fits use survival::concordance with timefix disabled. Archived clinical comparators use Hmisc::rcorr.cens. Both assign higher risk to shorter mean follow-up. The log-rank statistic uses survival::survdiff.

VaDER failed on regular Simulation 2 replicate 9 and HEART replicate 7. We retained the other fits, including those with fewer groups than requested. Two HEART and two PAQUID fits produced a single group. Each contributes C = 0.5 and has no defined log-rank statistic. The clinical summary distinguishes the number of fits from the number of available log-rank statistics. See the [failure audit](../2026-11-09/report/provenance/failed_runs.json).
