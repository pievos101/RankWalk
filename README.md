# RankWalk

**RankWalk<sub>MV</sub>** is the current multi-view method and the default in `fit_rankwalk`. It uses graph contrastive learning to cluster patients by their biomarker levels and how those levels change over time.

*RankWalk: Graph Contrastive Learning for Clustering Longitudinal Disease Trajectories*

**[Read the paper (PDF)](paper/RankWalk.pdf)** · **[Download the LaTeX ZIP](https://github.com/pievos101/RankWalk/raw/refs/heads/rankwalk-v2/paper/RankWalk-LaTeX.zip)** · [Source](paper/latex/RankWalk.tex) · [Supplement](paper/latex/Supplement.tex) · [Results and reproduction](evaluation/comparison/README.md)

**OUP format** · [Read the OUP paper (PDF)](paper/RankWalk-OUP.pdf) · [Download the OUP LaTeX ZIP](https://github.com/pievos101/RankWalk/raw/refs/heads/rankwalk-v2/paper/RankWalk-OUP-LaTeX.zip)

[Run RankWalk on the PBC2 cohort](#quick-start-with-real-patient-data) · [Use your own cohort](#use-your-own-cohort)

## How RankWalk works

Two patients can have similar biomarker levels today even if one patient’s levels are rising and the other’s are falling. RankWalk represents the same visits in two temporal graphs. Both connect consecutive visits within each patient. They differ in how they connect patients to one another.

- **Biomarker levels.** The first graph links visits with similar measured values.
- **Trajectory shape.** The second graph links visits with similar deviations from each patient’s own mean for each biomarker.

Centering changes only the choice of neighbors. Both encoders receive the original features. Jaccard-biased random walks guide contrastive learning separately in each graph. RankWalk then combines and standardizes the two patient embeddings for clustering. It uses complete histories for retrospective analysis.

## Quick start with real patient data

Cluster **312 patients** from the Mayo Clinic PBC2 study of primary biliary cholangitis. The [example script](examples/pbc2.py) reads 7,720 measurements from the [bundled data archive](evaluation/2026-11-09/benchmark_inputs.zip). It runs on CPU and requires no separate data download or R installation.

With Python 3.12 installed, run the following commands. On Windows, activate the environment with `.venv\Scripts\activate` in Command Prompt instead of the `source` line.

```sh
git clone --branch rankwalk-v2 https://github.com/pievos101/RankWalk.git
cd RankWalk
python -m venv .venv
source .venv/bin/activate
# Install CPU-only PyTorch on Linux and Windows. Skip this line on macOS.
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[fast]"
python examples/pbc2.py
```

The script writes **`build/pbc2_clusters.csv`** with one row per patient and two columns, `subject` and `cluster`. In a CPU run with seed 42, RankWalk produced 96 features per patient and K-means assigned 113, 99 and 100 patients to the three clusters. Counts can vary across environments. The labels 0, 1 and 2 have no risk ordering.

This example uses one Python fit. See the [reproduction guide](evaluation/comparison/README.md) for the repeated fits and survival analyses in the paper.

### Run the example interactively

From the repository root, load the same measurements into pandas. Each row represents one biomarker measured for one patient at one visit.

```python
from zipfile import ZipFile

import pandas as pd
import torch
from sklearn.cluster import KMeans
from rankwalk import fit_rankwalk

with ZipFile("evaluation/2026-11-09/benchmark_inputs.zip") as archive:
    with archive.open("data/clinical_PBC2_long.csv") as data:
        df = pd.read_csv(data)

torch.set_num_threads(1)
print(df.head())
features = fit_rankwalk(df, grid=True, backend="numba", seed=42)
labels = KMeans(n_clusters=3, n_init=100, random_state=42).fit_predict(features)
assignments = features.index.to_frame(index=False).assign(cluster=labels)
print(assignments.groupby("cluster").size())
assignments.to_csv("clusters.csv", index=False)
```

### Use your own cohort

Replace the ZIP loading step with `df = pd.read_csv("my_visits.csv", dtype={"subject": str})` if your file has these four columns.

| Column | Meaning | PBC2 example |
|---|---|---|
| `subject` | Patient ID, consistent across visits | Study participant ID |
| `time` | Numeric time since baseline, in one common unit | Years |
| `outcome` | Biomarker name or code | 1 = albumin, 2 = alkaline phosphatase, 3 = bilirubin, 4 = AST |
| `y` | Numeric measurement | Already transformed with `log(1 + value)` |

If your CSV has one row per visit, it might look like this (illustrative values).

```csv
subject,time,albumin,bilirubin
P001,0,3.8,1.2
P001,0.5,3.6,1.5
P002,0,4.0,0.9
P002,0.7,4.1,0.8
```

Use the following code in place of the ZIP loading step on your full cohort. List only the markers you want to cluster on.

```python
visits = pd.read_csv("my_visits.csv", dtype={"subject": str})
df = visits.melt(
    id_vars=["subject", "time"],
    value_vars=["albumin", "bilirubin"],
    var_name="outcome",
    value_name="y",
).dropna(subset=["y"])
```

Run the interactive example from `features = fit_rankwalk(...)` onward to save the labels in `clusters.csv`. Keep `grid=True` for irregular visits. For patients measured at the same scheduled times, use `grid=False`. Adjust `n_clusters` for your study. RankWalk returns a feature matrix indexed by patient ID, so use that index to associate labels with patients.

## Choose a method

The default **RankWalk<sub>MV</sub>** uses both graphs and returns 96 features per patient with mean pooling. The first 48 match **RankWalk<sub>SV</sub>** under the same settings. To fit only the original level graph, use `fit_rankwalk(df, method="original", grid=True, backend="numba", seed=42)`. See the [implementation guide](README_IMPLEMENTATION.md) for the lower-level `train_gnn` API.

## Results and reproduction

**Simulations.** Across 300 paired datasets, RankWalk<sub>MV</sub> achieved a higher mean adjusted Rand index than RankWalk<sub>SV</sub> in each of six settings. With regular visits, RankWalk<sub>MV</sub> scored 0.990 in both the clean and noisy mean-curve settings. TS2Vec led the regular regime-switching comparison with 0.961 versus 0.918 for RankWalk<sub>MV</sub>.

**Clinical cohorts.** Among marker-based methods, RankWalk<sub>MV</sub> had the highest mean C-index on AIDS, RankWalk<sub>SV</sub> on PBC2 and HEART, and kml3d on PAQUID. Visit timing alone scored higher than any marker-based method on AIDS and HEART.

- [Table 1 simulation results](evaluation/comparison/results/simulation_summary.csv) · [Paired wins, losses and ties](evaluation/comparison/results/paired_wins.csv)
- [Table 2 clinical results](evaluation/comparison/results/clinical_summary.csv) · [Additional paired analyses](evaluation/multiview/README.md)
- [Reproduce the paper, figures and tables](evaluation/comparison/README.md) · [Simulation equations and sampling schedules](paper/latex/Supplement.tex)

## Historical single-view evaluation

The [original RankWalk<sub>SV</sub> evaluation](evaluation/2026-11-09/single-view.md) includes the archived report, tables, scripts and reproduction instructions. It used different graph settings and additional cohorts.
