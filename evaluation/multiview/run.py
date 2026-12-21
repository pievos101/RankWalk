"""Refit the paired manuscript comparison from the repository input archive."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from rankwalk import fit_rankwalk

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "2026-11-09" / "benchmark_inputs.zip"
REPS = dict(S1_clean=50, S1_noisy=50, S1_irregular=50, S1_subject_curve=50,
            S2_regular=50, S2_irregular=50, PBC2=20, AIDS=20, HEART=20, PAQUID=30)


def inputs(archive, dataset, rep):
    def read(name):
        with archive.open(f"data/{name}.csv") as f:
            return pd.read_csv(f)

    if dataset.startswith("S"):
        df = read(f"{dataset}_{rep:02d}")
        targets = df.groupby("subject")[["cluster"]].first()
    else:
        targets = read(f"clinical_{dataset}_survival").set_index("id").sort_index()
        df = read(f"clinical_{dataset}_long")
        df = df[df.subject.isin(targets.index)]
    return df[["subject", "time", "outcome", "y"]], targets


def options(name, rep):
    simulation = name.startswith("S")
    irregular = "irregular" in name
    wide = name in ("HEART", "PAQUID")
    return dict(seed=(10000 if simulation else 20000) + rep,
                backend="numba", standardize=False,
                grid=irregular or not simulation, k_similarity=10 if wide else 5,
                overlap=0.8 if wide else 0.5,
                add_time=not irregular and name != "PAQUID",
                readout="interpolate" if irregular else
                        "padded" if simulation or name == "PAQUID" else "mean",
                epochs=200 if name == "AIDS" else 100,
                walk_length=5 if wide else 15 if name == "AIDS" else 20,
                top_k=5 if wide or name == "AIDS" else 10)


def score(views, targets, name, rep):
    if not views.index.equals(targets.index):
        raise ValueError("Mismatch between subject order and targets")
    simulation = name.startswith("S")
    k = 4 if simulation else 2 if name == "HEART" else 3
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        views.to_numpy(dtype=np.float64).tofile(path / "views.bin")
        targets.to_csv(path / "targets.csv", index=False)
        subprocess.run(["R", "--slave", "--vanilla", "-f", str(HERE / "score.R"), "--args", tmp,
                        str(options(name, rep)["seed"]), str(k)], check=True)
        if simulation:
            result = pd.read_csv(path / "labels.csv")
            result["id"] = targets.index
            result["true"] = targets.cluster.to_numpy()
        else:
            result = pd.read_csv(path / "scores.csv")
    return result.assign(dataset=name, rep=rep)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=list(REPS))
    parser.add_argument("--rep", type=int)
    parser.add_argument("--reference-loss", type=Path, metavar="LIBRARY",
                        help="Use the local AVX-512 loss48 library for numerical replay")
    args = parser.parse_args()
    trainer = None
    if args.reference_loss:
        from reference import reference_trainer
        trainer = reference_trainer(args.reference_loss.resolve())
    if args.rep is not None and (not args.dataset or not 1 <= args.rep <= REPS[args.dataset]):
        parser.error("--rep needs --dataset and a valid replicate number")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with ZipFile(ARCHIVE) as archive:
        for name in [args.dataset] if args.dataset else REPS:
            for rep in [args.rep] if args.rep else range(1, REPS[name] + 1):
                dest = args.out / f"{name}_{rep:02d}.csv"
                if dest.exists():
                    continue
                df, targets = inputs(archive, name, rep)
                views = fit_rankwalk(df, trainer=trainer, **options(name, rep))
                result = score(views, targets, name, rep)
                result.to_csv(dest.with_suffix(".tmp"), index=False)
                dest.with_suffix(".tmp").replace(dest)
                print(dest.name, flush=True)


if __name__ == "__main__":
    main()
