"""Combine archived observed-marker runs and new clinical scores, keyed by replicate."""
import argparse
import csv
from math import isclose
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "2026-11-09/report/data"
PAIRED = HERE.parent / "multiview/results"
ROWS = HERE.parents[1] / "paper/latex"
OUT = HERE / "results"
MAIN = ("S1_clean", "S1_noisy", "S2_regular")
EXTRA = ("S1_irregular", "S1_subject_curve", "S2_irregular")
COHORTS = {"PBC2": (312, 140, 3), "AIDS": (467, 188, 3),
           "HEART": (256, 54, 2), "PAQUID": (288, 103, 3)}
RANK = ["RankWalk_MV", "RankWalk_SV"]
BASE = {"fPCA": "fPCA", "DTW": "DTW", "kml3d": "kml3d",
        "TS2Vec_observed": "TS2Vec", "VaDER": "VaDER"}
METHODS = RANK + list(BASE.values())
CLINICAL = METHODS + ["Visit times"]
NEW = ("DTW", "kml3d")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(name, columns, rows):
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def collect(directory):
    data = []
    for cohort in COHORTS:
        for method in NEW:
            for i in range(1, 2 if method == "DTW" else 11):
                row, = read(directory / f"{cohort}_{method}_{i:02d}.csv")
                assert (row["cohort"], row["method"], int(row["replicate"])) == (cohort, method, i)
                assert int(row["observed_clusters"]) == int(row["k"]) and int(row["min_cluster"]) > 0
                data.append(row)
    keys = list(data[0])
    write("clinical_additions.csv", " ".join(keys), [[r[k] for k in keys] for r in data])


def load():
    sim, clin = {}, {}

    def add(dest, key, value):
        if key in dest:
            raise ValueError(f"Duplicate result {key}")
        dest[key] = value

    for r in read(PAIRED / "simulation_runs.csv"):
        for name, key in zip(RANK, ("multiview", "original")):
            add(sim, (r["dataset"], name, int(r["rep"])), float(r[key]))
    for r in read(ARCHIVE / "simulation_results.csv"):
        if r["scenario"] in MAIN and r["method"] in BASE:
            add(sim, (r["scenario"], BASE[r["method"]], int(r["replicate"])), float(r["ARI"]))

    def clinical(r, cohort, method, rep, chi):
        assert tuple(int(r[key]) for key in ("n", "events", "k")) == COHORTS[cohort]
        c = float(r["C_index"])
        stat = float(r[chi]) if r[chi] else None
        if stat is None:
            assert method == "VaDER" and c == .5 and int(float(r["observed_clusters"])) == 1
        assert 0 <= c <= 1 and (stat is None or 0 <= stat < float("inf"))
        add(clin, (cohort, method, int(rep)), (c, stat))

    for r in read(PAIRED / "clinical_runs.csv"):
        name = {"original": RANK[1], "multiview": RANK[0]}[r["method"]]
        clinical(r, r["dataset"], name, r["rep"], "chisq")
    mapping = {"fPCA": "fPCA", "TS2Vec": "TS2Vec", "VaDER_native": "VaDER",
               "TimeOnly": "Visit times", **{m: BASE[m] for m in NEW}}
    for file in [ARCHIVE / "clinical_extension_results.csv", OUT / "clinical_additions.csv"]:
        for r in read(file):
            if r["cohort"] in COHORTS and r["method"] in mapping and int(r["k"]) != 4:
                clinical(r, r["cohort"], mapping[r["method"]], r["replicate"], "logrank_chisq")

    expected = {(s, m, i) for s in MAIN + EXTRA for m in (METHODS if s in MAIN else RANK)
                for i in range(1, 51)} - {("S2_regular", "VaDER", 9)}
    assert set(sim) == expected and all(-1 <= v <= 1 for v in sim.values())
    counts = {m: 10 for m in CLINICAL}
    counts["DTW"] = 1
    expected = {(s, m, i) for s in COHORTS for m in CLINICAL
                for i in range(1, 1 + ((30 if s == "PAQUID" else 20) if m in RANK else counts[m]))}
    assert set(clin) == expected - {("HEART", "VaDER", 7)}
    return sim, clin


def summary(data, setting, method):
    values = [v for (s, m, _), v in data.items() if (s, m) == (setting, method)]
    columns = zip(*values) if isinstance(values[0], tuple) else [values]
    result = [len(values)]
    for column in columns:
        valid = [v for v in column if v is not None]
        result += [mean(valid), stdev(valid) if len(valid) > 1 else None]
    if isinstance(values[0], tuple):
        result.append(len(valid))
    return result


def tex(filename, rows):
    (ROWS / filename).write_text("".join(" & ".join(row) + r" \\" + "\n" for row in rows))


def cell(mu, sd, best):
    value = f"{mu:.3f}" + (rf"\pm{sd:.3f}" if sd is not None else "")
    if best:
        value = r"\mathbf{" + value + "}"
    return "$" + value + "$"


def label(method):
    return dict(zip(RANK, (r"\rwMV", r"\rwSV"))).get(method, method)


def tables(sim, clin):
    sims = {(s, m): summary(sim, s, m) for s in MAIN for m in METHODS}
    clinical = {(s, m): summary(clin, s, m) for s in COHORTS for m in CLINICAL}
    write("simulation_summary.csv", "setting method fits mean_ARI sd_ARI",
          [[s, m, *row] for (s, m), row in sims.items()])
    write("clinical_summary.csv", "cohort method n events k fits mean_C sd_C mean_chisq sd_chisq chisq_fits",
          [[s, m, *COHORTS[s], *row] for (s, m), row in clinical.items()])
    simrows, clinrows = [], []
    for m in METHODS:
        row = [label(m)]
        for s in MAIN:
            n, mu, sd = sims[s, m]
            row.append(cell(mu, sd, mu == max(sims[s, a][1] for a in METHODS)))
        simrows.append(row)
    # The archive keeps the timing control and one DTW score per cohort.
    # Table 2 presents marker-based methods and uses the ten verified DTW fits.
    repeats = read(OUT / "oup_dtw_repeats.csv")
    assert len(repeats) == 10 * len(COHORTS)
    dtw_sd = {}
    for cohort in COHORTS:
        fits = [r for r in repeats if r["cohort"] == cohort and r["method"] == "DTW"]
        assert sorted(int(r["replicate"]) for r in fits) == list(range(1, 11))
        c, chi = clin[cohort, "DTW", 1]
        for r in fits:
            assert isclose(float(r["C_index"]), c) and isclose(float(r["logrank_chisq"]), chi)
        dtw_sd[cohort] = stdev(float(r["C_index"]) for r in fits)
    for m in METHODS:
        row = [label(m)]
        for s in COHORTS:
            n, mu, sd, chi, _, valid = clinical[s, m]
            if m == "DTW":
                sd = dtw_sd[s]
            row += [cell(mu, sd, mu == max(clinical[s, a][1] for a in METHODS)), f"{chi:.1f}"]
        clinrows.append(row)
    tex("simulation_rows.tex", simrows)
    tex("clinical_rows.tex", clinrows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, help="directory of clinical.R outputs")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.collect:
        collect(args.collect)
    sim_data, clinical_data = load()
    write("simulation_runs.csv", "setting method replicate ARI",
          [[s, m, i, v] for (s, m, i), v in sorted(sim_data.items())])
    write("clinical_runs.csv", "cohort method replicate C_index logrank_chisq",
          [[s, m, i, *v] for (s, m, i), v in sorted(clinical_data.items())])
    tables(sim_data, clinical_data)
    print(f"Checked {len(sim_data)} simulation scores and {len(clinical_data)} clinical scores")
