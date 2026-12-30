"""Shared settings and helpers: paths, the four HVG workflows, the versions of the data, PCA, Harmony, UMAP, Leiden."""

import os
import subprocess
from pathlib import Path

import numpy as np
import scipy.io
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = Path(os.environ.get("RESULTS_DIR", HERE / "results"))
RSCRIPT = os.environ.get("RSCRIPT", "Rscript")

# HVG workflows: name in the figures, HVG statistic, counts the statistic uses, matrix that goes into the PCA
METHODS = {
    "libsize_dispersion": ("Disp reads", "dispersion", "reads", "lognorm"),
    "libsize_vst": ("VST reads", "vst", "reads", "lognorm"),
    "sct_sct": ("SCT reads", "sct", "reads", "sct"),
    "qsct_qsct": ("SCT qUMI", "sct", "qumi", "qsct"),
}
N_PCS = 30

# Versions of the data: folder with the counts, number of HVGs. The numbers of HVGs use the counts of the baseline.
VERSIONS = {
    "baseline": ("baseline", 2000),
    "neighbors": ("neighbors", 2000),
    "low_gene_dropout": ("low_gene_dropout", 2000),
    "low_gene_bursts": ("low_gene_bursts", 2000),
    "500hvg": ("baseline", 500),
    "1000hvg": ("baseline", 1000),
    "5000hvg": ("baseline", 5000),
    "10000hvg": ("baseline", 10000),
}


def run_r(script, *args, threads=2):
    """Run an R script. Several run at once, so each gets few threads for its linear algebra."""
    limit = {v: str(threads) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    subprocess.run([RSCRIPT, str(HERE / script), *map(str, args)], check=True, env={**os.environ, **limit})


def write_counts(folder, counts, genes, cells):
    """Counts (cells x genes) as the genes x cells matrix that the R scripts read."""
    folder.mkdir(parents=True, exist_ok=True)
    scipy.io.mmwrite(folder / "counts.mtx", sp.csc_matrix(counts.T).astype(np.int64), field="integer")
    (folder / "genes.txt").write_text("\n".join(genes) + "\n")
    (folder / "cells.txt").write_text("\n".join(cells) + "\n")


def read_qumi(folder):
    """Quasi-UMIs, cells x genes."""
    return np.asarray(scipy.io.mmread(folder / "qumi" / "qumi.mtx").todense()).T


def pca(X, n=50):
    """PCA of a cells x genes matrix. Returns the scores, the loadings (largest loading of each PC positive) and each
    PC's share of the total variance."""
    X = np.asarray(X, dtype=np.float64)
    U, s, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    scores, loadings = U[:, :n] * s[:n], Vt[:n].T
    sign = np.sign(loadings[np.abs(loadings).argmax(axis=0), np.arange(n)])
    return scores * sign, loadings * sign, s**2 / (s**2).sum()


def harmony(scores, obs, all_iterations=False):
    """Harmony on tumor. The default stopping rule can quit after one or two iterations; all_iterations runs all 10."""
    import harmonypy

    options = dict(epsilon_harmony=-np.inf, max_iter_harmony=10) if all_iterations else {}
    fit = harmonypy.run_harmony(
        np.asarray(scores, dtype=np.float64), obs[["tumor"]].astype(str), "tumor", random_state=0, verbose=False, **options
    )
    Z = np.asarray(fit.Z_corr)
    return Z.T if Z.shape[0] != scores.shape[0] else Z


def umap(X):
    from umap import UMAP

    return UMAP(n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(X)


def leiden(X, resolutions):
    """Leiden clusters (modularity) at each resolution, on one nearest-neighbor graph (k = 15)."""
    import anndata as ad
    import scanpy as sc

    g = ad.AnnData(np.zeros((len(X), 1), dtype=np.float32))
    g.obsm["X"] = np.asarray(X, dtype=np.float32)
    sc.pp.neighbors(g, n_neighbors=15, use_rep="X", random_state=0)
    labels = np.empty((len(resolutions), len(X)), dtype=np.int16)
    for i, r in enumerate(resolutions):
        sc.tl.leiden(g, resolution=r, random_state=0, flavor="igraph", n_iterations=-1, directed=False)
        labels[i] = g.obs["leiden"].astype(int).values
    return labels
