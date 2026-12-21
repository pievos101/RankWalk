# RankWalk

**RankWalk<sub>MV</sub>** is the current multi-view method and the default in `fit_rankwalk`. It uses graph contrastive learning to cluster patients by their biomarker levels and how those levels change over time.

*RankWalk: Graph Contrastive Learning for Clustering Longitudinal Disease Trajectories*

**[Read the paper (PDF)](paper/RankWalk.pdf)** · **[Download the LaTeX ZIP](https://github.com/pievos101/RankWalk/raw/refs/heads/rankwalk-v2/paper/RankWalk-LaTeX.zip)** · [Source](paper/latex/RankWalk.tex) · [Supplement](paper/latex/Supplement.tex) · [Results and reproduction](evaluation/comparison/README.md)

## How RankWalk works

Two patients can have similar biomarker levels today even if one patient’s levels are rising and the other’s are falling. RankWalk represents the same visits in two temporal graphs. Both connect consecutive visits within each patient. They differ in how they connect patients to one another.

- **Biomarker levels.** The first graph links visits with similar measured values.
- **Trajectory shape.** The second graph links visits with similar deviations from each patient’s own mean for each biomarker.

Centering changes only the choice of neighbors. Both encoders receive the original features. Jaccard-biased random walks guide contrastive learning separately in each graph. RankWalk then combines and standardizes the two patient embeddings for clustering. It uses complete histories for retrospective analysis.

## Choose a method

Install the current version from the `rankwalk-v2` branch.

```sh
git clone --branch rankwalk-v2 https://github.com/pievos101/RankWalk.git
cd RankWalk
python -m pip install -e '.[fast]'
```

Use a long pandas DataFrame `df` with columns `subject`, `time`, `outcome` (biomarker name) and `y` (measurement). Set `grid=True` for irregular visits and omit it for aligned visits.

```python
from rankwalk import fit_rankwalk
from sklearn.cluster import KMeans

features = fit_rankwalk(df, grid=True, backend="numba")  # default method="multiview"
clusters = KMeans(n_clusters=3, n_init=100, random_state=42).fit_predict(features)
assignments = features.index.to_frame(index=False).assign(cluster=clusters)
```

The example uses three clusters. With default mean pooling, RankWalk<sub>MV</sub> returns 96 features per patient. The first 48 match the original **RankWalk<sub>SV</sub>** representation under the same settings. To fit just the original single-view model, use `fit_rankwalk(df, method="original", grid=True, backend="numba")`. See the [implementation guide](README_IMPLEMENTATION.md) for the lower-level `train_gnn` API.

## Results and reproduction

**Simulations.** Across 300 paired datasets, RankWalk<sub>MV</sub> achieved a higher mean adjusted Rand index than RankWalk<sub>SV</sub> in each of six settings. With regular visits, RankWalk<sub>MV</sub> scored 0.990 in both the clean and noisy mean-curve settings. TS2Vec led the regular regime-switching comparison with 0.961 versus 0.918 for RankWalk<sub>MV</sub>.

**Clinical cohorts.** Among marker-based methods, RankWalk<sub>MV</sub> had the highest mean C-index on AIDS, RankWalk<sub>SV</sub> on PBC2 and HEART, and kml3d on PAQUID. Visit timing alone scored higher than any marker-based method on AIDS and HEART.

- [Table 1 simulation results](evaluation/comparison/results/simulation_summary.csv) · [Paired wins, losses and ties](evaluation/comparison/results/paired_wins.csv)
- [Table 2 clinical results](evaluation/comparison/results/clinical_summary.csv) · [Additional paired analyses](evaluation/multiview/README.md)
- [Reproduce the paper, figures and tables](evaluation/comparison/README.md) · [Simulation equations and sampling schedules](paper/latex/Supplement.tex)

## Historical single-view evaluation

The [original RankWalk<sub>SV</sub> evaluation](evaluation/2026-11-09/single-view.md) includes the archived report, tables, scripts and reproduction instructions. It used different graph settings and additional cohorts.
