"""Cluster the bundled PBC2 liver tests with multi-view RankWalk."""

from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import torch
from sklearn.cluster import KMeans

from rankwalk import fit_rankwalk


def main():
    root = Path(__file__).resolve().parents[1]
    archive = root / "evaluation/2026-11-09/benchmark_inputs.zip"
    with ZipFile(archive) as inputs:
        with inputs.open("data/clinical_PBC2_long.csv") as data:
            df = pd.read_csv(data)

    # The visits are irregular. The archived markers are already log-transformed.
    print(f"Fitting RankWalk on {len(df):,} measurements from {df.subject.nunique()} patients...")
    torch.set_num_threads(1)
    features = fit_rankwalk(df, grid=True, backend="numba", seed=42)
    labels = KMeans(n_clusters=3, n_init=100, random_state=42).fit_predict(features)
    assignments = features.index.to_frame(index=False).assign(cluster=labels)

    output = root / "build/pbc2_clusters.csv"
    output.parent.mkdir(exist_ok=True)
    assignments.to_csv(output, index=False)
    print(f"Embedding shape: {features.shape}")
    print(assignments.groupby("cluster").size().rename("patients"))
    print(f"Saved {len(assignments)} assignments to {output}")


if __name__ == "__main__":
    main()
