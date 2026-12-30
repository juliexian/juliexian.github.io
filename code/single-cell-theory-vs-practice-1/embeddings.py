"""HVGs, PCA, Harmony and UMAP of the four workflows.

    python embeddings.py [version ...]

HVGs are chosen per tumor and then combined: genes are ordered by the number of tumors that have them among their top n, ties
by their median rank in those tumors. Writes results/<version>/{hvg_lists.csv, variance_per_pc.csv, pc1_loadings.csv,
pc2_loadings.csv, methods/<workflow>.npz}, and next to the counts the quasi-UMIs and SCTransform fits."""

import sys

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp
from joblib import Parallel, delayed

from utils import METHODS, N_PCS, RESULTS, VERSIONS, harmony, pca, read_qumi, run_r, umap, write_counts


class Counts:
    """Reads, quasi-UMIs, their normalizations over all cells and the HVG statistics per tumor, for one folder of counts."""

    def __init__(self, source):
        self.folder = RESULTS / source
        a = ad.read_h5ad(self.folder / "cells.h5ad")
        self.obs, self.genes = a.obs, a.var_names
        self.tumor = a.obs.tumor.astype(str).values
        self.tumors = sorted(set(self.tumor))
        reads = a.X.toarray().astype(np.float64)
        if not (self.folder / "qumi" / "qumi.mtx").exists():
            (self.folder / "qumi").mkdir(exist_ok=True)
            scipy.io.mmwrite(self.folder / "qumi" / "tpm.mtx", sp.csc_matrix(a.layers["tpm"].T))
            run_r("quasi_umis.R", self.folder / "qumi")
            (self.folder / "qumi" / "tpm.mtx").unlink()
        self.counts = {"reads": reads, "qumi": read_qumi(self.folder).astype(np.float64)}

        # Matrices for the PCA: log-normalized reads, SCTransform residuals of the reads and of the quasi-UMIs
        depth = reads.sum(axis=1)
        self.matrix = {"lognorm": np.log1p(reads / depth[:, None] * np.median(depth))}
        self.in_model = {"lognorm": np.ones(len(self.genes), dtype=bool)}
        for name, counts in (("sct", "reads"), ("qsct", "qumi")):
            fit = self.sctransform(self.folder / name, self.counts[counts], self.genes, self.obs.index)
            self.in_model[name] = fit.in_model.values
            modelled = (self.folder / name / "sct_genes.txt").read_text().split()
            residuals = np.fromfile(self.folder / name / "sct_residuals.f32", dtype=np.float32)
            self.matrix[name] = np.zeros(reads.shape, dtype=np.float32)
            self.matrix[name][:, self.genes.get_indexer(modelled)] = residuals.reshape(len(self.obs), -1)

        jobs = [(m, t) for m in METHODS for t in self.tumors]
        values = Parallel(n_jobs=12, prefer="threads")(delayed(self.statistic)(m, t) for m, t in jobs)
        self.statistics = dict(zip(jobs, values))

    @staticmethod
    def sctransform(folder, counts, genes, cells):
        if not (folder / "sct_gene_attr.csv").exists():
            write_counts(folder, counts, genes, cells)
            run_r("sctransform.R", folder)
            (folder / "counts.mtx").unlink()
        return pd.read_csv(folder / "sct_gene_attr.csv", index_col=0)

    def statistic(self, method, tumor):
        """HVG statistic of each gene detected in at least 3 cells of the tumor."""
        _, kind, counts, _ = METHODS[method]
        cells = self.tumor == tumor
        X = self.counts[counts][cells]
        ok = (X > 0).sum(axis=0) >= 3
        if kind == "sct":
            folder = self.folder / "sct_per_tumor" / f"{counts}_{tumor}"
            value = self.sctransform(folder, X[:, ok], self.genes[ok], self.obs.index[cells]).residual_variance.values
            (folder / "sct_residuals.f32").unlink(missing_ok=True)
        elif kind == "dispersion":
            b = ad.AnnData(self.matrix["lognorm"][cells][:, ok].astype(np.float32))
            sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor="seurat")
            value = b.var.dispersions_norm.values
        else:
            b = ad.AnnData(sp.csr_matrix(X[:, ok].astype(np.float32)))
            sc.pp.highly_variable_genes(b, n_top_genes=2000, flavor="seurat_v3")
            value = b.var.variances_norm.values
        return pd.Series(value, index=self.genes[ok]).reindex(self.genes)

    def hvgs(self, method, n, excluded):
        candidates = pd.Series(~excluded & self.in_model[METHODS[method][3]], index=self.genes)
        statistics = pd.DataFrame({t: self.statistics[method, t] for t in self.tumors})
        ranks = statistics.where(candidates, axis=0).rank(ascending=False, method="first")
        top = ranks <= n
        order = pd.DataFrame({"tumors": top.sum(axis=1), "median_rank": ranks.where(top).median(axis=1)})
        order = order[order.tumors > 0].sort_values(["tumors", "median_rank"], ascending=[False, True])
        return self.genes.isin(order.index[:n])

    def pca_input(self, method, hvgs):
        """Log-normalized values are scaled (and clipped at 10 SDs), SCTransform residuals only centered."""
        kind = METHODS[method][3]
        X = np.asarray(self.matrix[kind][:, hvgs], dtype=np.float64)
        X = X - X.mean(axis=0)
        if kind == "lognorm":
            sd = X.std(axis=0)
            X = np.clip(X / np.where(sd > 0, sd, 1), -10, 10)
        return X


def embed(X, obs, file, all_iterations):
    """PCA, Harmony on the first 30 PCs and UMAP. Returns the % of the total variance per PC before and after Harmony, and the
    loadings of PCs 1 and 2 after Harmony (projection of the genes on the corrected scores)."""
    scores, _, ratio = pca(X)
    corrected = harmony(scores[:, :N_PCS], obs, all_iterations)
    np.savez_compressed(file, harmony=corrected, umap_harmony=umap(corrected), cells=obs.index.values.astype(str))
    variance = {
        "before Harmony": pd.Series(100 * ratio[:50]),
        "after Harmony": pd.Series(100 * corrected.var(axis=0, ddof=1) / X.var(axis=0, ddof=1).sum()),
    }
    W = (X - X.mean(axis=0)).T @ (corrected[:, :2] - corrected[:, :2].mean(axis=0))
    return variance, W / np.linalg.norm(W, axis=0)


versions = sys.argv[1:] or list(VERSIONS)
excluded_genes = pd.read_csv(RESULTS / "baseline" / "excluded_genes.csv", index_col=0).index
for source in dict.fromkeys(VERSIONS[v][0] for v in versions):
    data = Counts(source)
    for v in [v for v in versions if VERSIONS[v][0] == source]:
        out = RESULTS / v
        (out / "methods").mkdir(parents=True, exist_ok=True)
        hvgs = {m: data.hvgs(m, VERSIONS[v][1], data.genes.isin(excluded_genes)) for m in METHODS}
        pd.DataFrame(hvgs, index=data.genes).to_csv(out / "hvg_lists.csv")
        done = Parallel(n_jobs=4)(
            delayed(embed)(data.pca_input(m, hvgs[m]), data.obs, out / "methods" / f"{m}.npz", v == "neighbors")
            for m in METHODS
        )
        variance = pd.DataFrame({(METHODS[m][0], s): x for m, (var, _) in zip(METHODS, done) for s, x in var.items()})
        variance.index = pd.Index(np.arange(1, len(variance) + 1), name="PC")
        variance.to_csv(out / "variance_per_pc.csv")
        for pc in (1, 2):
            loadings = {m: pd.Series(W[:, pc - 1], index=data.genes[hvgs[m]]) for m, (_, W) in zip(METHODS, done)}
            pd.DataFrame(loadings).to_csv(out / f"pc{pc}_loadings.csv")
        print(v, "done", flush=True)
