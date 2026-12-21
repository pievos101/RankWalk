"""Summarize paired fits from the released labels or run.py outputs."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

SIM = {"S1_clean": "S1 clean", "S1_noisy": "S1 noisy", "S1_irregular": "S1 irregular",
       "S1_subject_curve": "S1 shared curve", "S2_regular": "S2 regular",
       "S2_irregular": "S2 irregular"}
CLIN = {"PBC2": 20, "AIDS": 20, "HEART": 20, "PAQUID": 30}
METHODS = ["original", "multiview"]


def load_data(results, runs):
    if runs is None:
        return (pd.read_csv(results / "simulation_labels.csv.gz"),
                pd.read_csv(results / "clinical_runs.csv"))

    def collect(counts):
        files = [runs / f"{name}_{rep:02d}.csv" for name, count in counts.items()
                 for rep in range(1, count + 1)]
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    labels = collect(dict.fromkeys(SIM, 50))
    clinical = collect(CLIN)
    labels.to_csv(results / "simulation_labels.csv.gz", index=False,
                  compression={"method": "gzip", "mtime": 0})
    clinical.to_csv(results / "clinical_runs.csv", index=False, float_format="%.12g")
    return labels, clinical


def summarize(labels, clinical, results, latex):
    sim_rows, clinical_rows, ari, means, stats = [], [], [], [], []
    if len(labels) != 60000 or len(clinical) != 180:
        raise ValueError("Incomplete paired experiment")
    for name, title in SIM.items():
        scores = []
        subset = labels[labels.dataset == name]
        for rep in range(1, 51):
            part = subset[subset.rep == rep]
            if len(part) != 200 or part.id.nunique() != 200:
                raise ValueError(f"Expected 200 distinct subjects for {name} {rep}")
            pair = [adjusted_rand_score(part.true, part[m]) for m in METHODS]
            scores.append(pair)
            ari.append([name, rep, *pair])
        original, multi = np.array(scores).T
        delta = multi - original
        boot = np.random.default_rng(10802).choice(delta, size=(20000, 50))
        ci = np.quantile(boot.mean(axis=1), [.025, .975])
        means.append([name, original.mean(), original.std(ddof=1), multi.mean(),
                      multi.std(ddof=1), delta.mean(), *ci])
        sim_rows.append(f"{title} & {original.mean():.3f} & {multi.mean():.3f} & "
                        f"{delta.mean():+.3f}" + r" \\")
    for name, count in CLIN.items():
        columns = []
        cohort = clinical[clinical.dataset == name]
        for method in METHODS:
            part = cohort[cohort.method == method]
            if sorted(part.rep) != list(range(1, count + 1)) or cohort.n.nunique() != 1:
                raise ValueError(f"Incomplete or inconsistent {name} {method}")
            c, chi = part.C_index, part.chisq
            if c.isna().any() or chi.isna().any():
                raise ValueError("Missing clinical scores")
            stats.append([name, method, count, part.n.iloc[0], part.k.iloc[0],
                          c.mean(), c.std(), chi.mean(), chi.std()])
            columns.append(f"{c.mean():.3f} & {chi.mean():.2f}")
        clinical_rows.append(f"{name} & {cohort.n.iloc[0]} & " + " && ".join(columns) + r" \\")

    def save(rows, header, filename):
        pd.DataFrame(rows, columns=header.split()).to_csv(
            results / filename, index=False, float_format="%.12g")

    save(ari, "dataset rep original multiview", "simulation_runs.csv")
    save(means, "dataset original_mean original_sd multiview_mean multiview_sd delta lo hi",
         "simulation_summary.csv")
    save(stats, "dataset method repeats n k mean_C sd_C mean_chisq sd_chisq",
         "clinical_summary.csv")
    if latex is not None:
        latex.mkdir(parents=True, exist_ok=True)
        for filename, rows in [("paired_simulation", sim_rows), ("paired_clinical", clinical_rows)]:
            (latex / f"{filename}_rows.tex").write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="directory with all 390 run.py outputs")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--latex", type=Path, help="optional directory for paired-only rows")
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    summarize(*load_data(args.results, args.runs), args.results, args.latex)
