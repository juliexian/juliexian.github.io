"""Leiden clusters of each embedding: the finest clustering whose adjusted Rand index is at least 0.9 across 50 random 80%
subsamples of the cells.

    python clusters.py [version ...]

Writes results/<version>/clusters/{sweep, chosen_resolution, leiden_clusters}.csv."""

import multiprocessing as mp
import os
import sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"  # one thread per worker

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, calinski_harabasz_score

from utils import METHODS, RESULTS, VERSIONS, leiden

RESOLUTIONS = np.round(np.arange(0.05, 2.001, 0.05), 2)
N_SUBSAMPLES, SHARE, MIN_ARI = 50, 0.8, 0.9


def cluster(version, method, subsample):
    """Clusters of all cells (subsample None) or of one random 80% of them, in the same embedding."""
    X = EMBEDDING[version, method]
    if subsample is None:
        return leiden(X, RESOLUTIONS)
    cells = np.sort(np.random.default_rng(1000 + subsample).choice(len(X), int(SHARE * len(X)), replace=False))
    return cells, leiden(X[cells], RESOLUTIONS)


versions = sys.argv[1:] or list(VERSIONS)
files = {(v, m): RESULTS / v / "methods" / f"{m}.npz" for v in versions for m in METHODS}
EMBEDDING = {k: np.load(f)["harmony"] for k, f in files.items()}
jobs = [(v, m, b) for v, m in EMBEDDING for b in [None, *range(N_SUBSAMPLES)]]
with mp.get_context("fork").Pool(int(os.environ.get("WORKERS", min(48, os.cpu_count())))) as pool:
    done = dict(zip(jobs, pool.starmap(cluster, jobs, chunksize=1)))

lineage = pd.read_csv(RESULTS / "hierarchy_coordinates.csv", index_col=0).lineage
for v in versions:
    sweep, chosen, labels = [], [], pd.DataFrame(index=lineage.index)
    for m in METHODS:
        full = done[v, m, None]
        for i, r in enumerate(RESOLUTIONS):
            ari = [adjusted_rand_score(full[i][cells], sub[i]) for cells, sub in (done[v, m, b] for b in range(N_SUBSAMPLES))]
            k = len(set(full[i]))
            vrc = calinski_harabasz_score(EMBEDDING[v, m], full[i]) if k > 1 else np.nan
            q25, q75 = np.percentile(ari, [25, 75])
            sweep.append(
                dict(method=m, resolution=r, k=k, stability=np.mean(ari), stability_q25=q25, stability_q75=q75, vrc=vrc)
            )
        s = pd.DataFrame([x for x in sweep if x["method"] == m])
        best = s[s.stability >= MIN_ARI].sort_values(["k", "stability"], ascending=False).iloc[0]
        chosen.append(best)
        # Number the clusters from the AC-like to the OC-like end; only the names use the lineage score
        c = full[int(np.argmin(np.abs(RESOLUTIONS - best.resolution)))]
        order = lineage.groupby(c).median().sort_values().index
        labels[m] = pd.Series(c, index=labels.index).map({x: f"L{i + 1}" for i, x in enumerate(order)})
    out = RESULTS / v / "clusters"
    out.mkdir(exist_ok=True)
    pd.DataFrame(sweep).to_csv(out / "sweep.csv", index=False)
    pd.DataFrame(chosen).to_csv(out / "chosen_resolution.csv", index=False)
    labels.to_csv(out / "leiden_clusters.csv")
    print(v, {METHODS[c.method][0]: int(c.k) for c in chosen}, flush=True)
