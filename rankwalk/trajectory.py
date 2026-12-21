"""Full-history, subject-level RankWalk representations."""
import numpy as np
import pandas as pd
import torch

from .build_temporal_graph import build_temporal_graph, build_temporal_graph_grid
from .gnn import train_gnn
from .utils import compute_jaccard_fast, compute_jaccard_sparse


def _readout(z, subjects, times, mode, grid):
    rows = []
    for subject in np.unique(subjects):
        ix = np.flatnonzero(subjects == subject)
        if mode == "mean":
            rows.append(z[ix].mean(axis=0))
        elif mode == "interpolate":
            ix = ix[np.argsort(times[ix])]
            rows.append(np.column_stack([
                np.interp(grid, times[ix], feature) for feature in z[ix].T
            ]).ravel())
        else:
            rows.append(z[ix].ravel())  # Graph nodes are in subject/visit order.
    width = max(map(len, rows))
    return np.stack([np.pad(row, (0, width - len(row))) for row in rows])


def fit_rankwalk(data, *, method="multiview", grid=False, readout="mean",
                 k_similarity=5, n_bins=5, overlap=0.5, add_time=True,
                 standardize=True, seed=42, epochs=100, walk_length=20,
                 top_k=10, backend="torch", device="cpu", verbose=False, trainer=None):
    """Fit RankWalk to long data and return a DataFrame indexed by subject.

    Required columns are subject, time, outcome and y. Extra columns are ignored.
    Use method="original" for a single fit. Multi-View appends a second fit
    using centered marker values for neighbor selection only. Both views use
    the original features. The two fits share random seeds but no parameters.

    For irregular visits set grid=True for overlapping windows. add_time
    appends a standardized time channel (regular nodes already include time).
    Readouts are "mean", "padded" (time-major, right zero padding), or
    "interpolate" (ten equally spaced points over the observed time range).
    Sample standardization across subjects follows concatenation. Set
    standardize=False to do this externally, e.g. with R scale().

    The optional trainer must follow the train_gnn interface. It is used
    for replaying the manuscript's numerical reference implementation.
    This is retrospective cohort clustering. Centering uses whole histories.
    """
    if trainer is None:
        trainer = train_gnn
    if method not in ("original", "multiview"):
        raise ValueError("method must be 'original' or 'multiview'")
    if readout not in ("mean", "padded", "interpolate"):
        raise ValueError("Unknown trajectory readout")
    if k_similarity < 1 or n_bins < 1 or seed is None:
        raise ValueError("Positive neighbor and bin counts and a fixed seed are required")
    df = data.loc[:, ["subject", "time", "outcome", "y"]].copy()
    if df.empty or df[["subject", "outcome"]].isna().any().any():
        raise ValueError("Nonempty data with subject and outcome identifiers required")
    if not np.isfinite(df.time).all() or np.isinf(df.y).any():
        raise ValueError("Times must be finite and measurements cannot be infinite")
    # Integer codes avoid coercing string IDs or large integers through float.
    df["subject"], labels = pd.factorize(df.subject, sort=True)
    df["cluster"] = 0
    points = np.linspace(df.time.min(), df.time.max(), 10)
    blocks = {}
    for view in (["level", "centered"] if method == "multiview" else ["level"]):
        if view == "centered":
            df["y"] = df.y - df.groupby(["subject", "outcome"]).y.transform("mean")
        options = dict(k_similarity=k_similarity, rng=np.random.RandomState(seed))
        if grid:
            graph, _ = build_temporal_graph_grid(
                df, n_bins=n_bins, overlap=overlap, verbose=verbose, **options)
        else:
            graph, _ = build_temporal_graph(df, **options)

        nodes = list(graph.nodes.values())
        keys = [(n["subject"], n.get("visit"), n["time"]) for n in nodes]
        if view == "level":
            reference = keys
            subjects = np.array([n["subject"] for n in nodes])
            times = np.array([n["time"] for n in nodes])
            if not np.array_equal(np.unique(subjects), np.arange(len(labels))):
                raise ValueError("Some subjects have no usable graph nodes")
            x = torch.tensor(np.stack([n["features"] for n in nodes]), dtype=torch.float32)
            if add_time:
                t = torch.tensor(times, dtype=x.dtype)[:, None]
                x = torch.cat([x, (t - t.mean()) / (t.std() + 1e-8)], dim=1)
        elif keys != reference:
            raise ValueError("Subject and visit alignment changed between views")

        edges = list(graph.edges(data=True))
        if not edges:
            raise ValueError("No edges. Check times, grid settings and k_similarity")
        index = torch.tensor([(int(i), int(j)) for u, v, _ in edges
                              for i, j in ((u, v), (v, u))]).T.contiguous()
        types = torch.tensor([a["edge_type"] for _, _, a in edges]).repeat_interleave(2)
        similarity = compute_jaccard_sparse if backend == "numba" else compute_jaccard_fast
        z = trainer(x, index, types, similarity(index, len(nodes)),
                      epochs=epochs, walk_length=walk_length, top_k=top_k,
                      seed=seed, backend=backend, device=device, verbose=verbose)
        blocks[view] = _readout(z.cpu().numpy(), subjects, times, readout, points)

    features = np.column_stack(list(blocks.values())).astype(np.float64)
    if standardize:
        features -= features.mean(axis=0)
        scale = features.std(axis=0, ddof=1) if len(labels) > 1 else np.ones(features.shape[1])
        features /= np.where(scale > 0, scale, 1)
    columns = [f"{view}_{i}" for view, block in blocks.items() for i in range(block.shape[1])]
    return pd.DataFrame(features, index=pd.Index(labels, name="subject"), columns=columns)
