# Reproduce the paired RankWalk comparison

[Manuscript](../../paper/RankWalk-OUP.pdf) · [LaTeX ZIP](../../paper/RankWalk-OUP-LaTeX.zip) · [Original evaluation and baseline scripts](../2026-11-09/README.md)

The manuscript calls `multiview` **RankWalk<sub>MV</sub>** and `original` **RankWalk<sub>SV</sub>**. Both use the archived [inputs](../2026-11-09/benchmark_inputs.zip), including the corrected PAQUID endpoint. See the [full benchmark](../comparison/README.md) for all comparators and the ggplot2 figures. Run commands from the repository root on `rankwalk-v2`.

## Regenerate the new tables without fitting models

The [results](results) include synthetic labels and aggregate clinical scores per fit. No individual clinical assignments are released. With NumPy, pandas and scikit-learn installed, run the following to recompute all 600 simulation ARIs, paired differences, clinical means and the full comparison tables. The manuscript builds with TeX Live, BibTeX and latexmk.

```sh
python evaluation/multiview/summarize.py --results evaluation/multiview/results
python evaluation/comparison/compare.py
make -C paper
```

- [Simulation summaries](results/simulation_summary.csv) and [per-run ARIs](results/simulation_runs.csv) use 50 paired datasets per setting. The last two columns in the summary give the 2.5th and 97.5th percentiles of mean paired ARI differences over 20,000 within-setting bootstrap draws (seed 10802). Comparisons are exploratory with no multiplicity correction.
- [Clinical summaries](results/clinical_summary.csv) and [per-fit scores](results/clinical_runs.csv) use the same patients repeatedly. SD measures variation across fits. The C-index orders clusters by observed mean follow-up in the same cohort. Timing, censoring and observation intensity can influence it. No prospective risk or early assignment is evaluated.

## Fit from the archived inputs

Use Python 3.12 and R with the survival package. The study used R 4.5.0, survival 3.8-3 and the [listed Python versions](requirements.txt). The commands use the checkout directly so that optional example dependencies such as node2vec do not change the pinned NumPy version. The Numba CPU backend is required for these scripts. A full run trains 780 encoders and can take hours. The first example runs a single matched replicate.

```sh
python -m pip install -r evaluation/multiview/requirements.txt
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python evaluation/multiview/run.py --out build/check --dataset S2_regular --rep 1
python evaluation/multiview/run.py --out build/refits
python evaluation/multiview/summarize.py --runs build/refits --results build/results --latex build/rows
```

Each completed pair is checkpointed. Use a fresh directory when changing the numerical backend or settings. The optional `--latex` flag writes paired-only rows for inspection. The manuscript tables come from `evaluation/comparison/compare.py`, which reads `evaluation/multiview/results`. Review new scores before replacing the released CSVs and regenerating the figures.

### Numerical replay of the published fits

The paired study used a fused CPU implementation of the weighted InfoNCE loss. The package uses the same objective with Torch reductions. Float32 rounding can change the best epoch or cluster assignments. The archived original ARI agreed with 299 of 300 paired original refits within 1e-10. S1 shared curve replicate 46 differed by 0.0129 ARI. The tables consistently use the paired refits.

To replay the study's reduction order on x86-64 Linux with AVX-512F and GNU C++, use the optional local library below. The package itself requires no C++ build. This path fixes the embedding width at 48 and the number of negatives at 20. Different software or hardware may still yield small differences.

```sh
mkdir -p build
g++ -O3 -march=native -ffast-math -shared -fPIC evaluation/multiview/loss48.cpp -o build/loss48.so
python evaluation/multiview/run.py --reference-loss build/loss48.so --out build/replay
python evaluation/multiview/summarize.py --runs build/replay --results build/replay-results --latex build/replay-rows
```

## Paired design

Each fit uses the first graph for both the original result and the first RankWalk<sub>MV</sub> block. For the second graph, subtract the observed mean for each subject and marker before window aggregation. Only neighbor selection changes. The node inputs, temporal connections, random subspace seeds, encoder settings and subject order match. Each graph gets its own Jaccard similarities, sampled walks and GCN fit. R scales each feature across patients, replaces constant coordinates with zero and resets the same seed before each k-means fit. Clinical events, simulated labels and hidden regimes are excluded from the input features.

| Setting | Graph | Readout | Epochs | Walk length / top k |
|---|---|---|---:|---|
| Regular simulations | Aligned visits, 5 neighbors | Flatten visits | 100 | 20 / 10 |
| Irregular simulations | Windows, 5 neighbors, 50% overlap | Interpolate onto 10 equally spaced times | 100 | 20 / 10 |
| PBC2 | Windows, 5 neighbors, 50% overlap | Mean | 100 | 20 / 10 |
| AIDS | Windows, 5 neighbors, 50% overlap | Mean | 200 | 15 / 5 |
| HEART | Windows, 10 neighbors, 80% overlap | Mean | 100 | 5 / 5 |
| PAQUID | Windows, 10 neighbors, 80% overlap | Zero-padded flattened visits | 100 | 5 / 5 |

Window width is one fifth of the observed time range. The regular simulation script retains both original time channels. Irregular simulations and PAQUID use no added time coordinate. The other clinical fits append standardized time. Simulation seeds are 10000 + replicate with four clusters and 50 starts. Clinical seeds are 20000 + replicate with 100 starts and three clusters except HEART (two). PAQUID uses age at dementia onset and 30 fits. Other cohorts use 20 fits. Clinical scoring uses survival::concordance with timefix disabled and survival::survdiff.
