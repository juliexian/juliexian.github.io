import anndata as ad
import scanpy as sc
from atera_utils import PT, orient, residual_pca

# 2,000 highly variable genes (Seurat v3 method, on raw counts). The log-normalized copy is kept for NMF later.
a = ad.AnnData(Xk.tocsr(), obs=kept)
a.var_names = genes
a.layers["counts"] = a.X.copy()
sc.pp.normalize_total(a, target_sum=kept.n_count.median())
sc.pp.log1p(a)
sc.pp.highly_variable_genes(a, n_top_genes=2000, flavor="seurat_v3", layer="counts")
hvg = np.flatnonzero(a.var.highly_variable.values)
hv_names = genes[hvg]

# Approximate NB GLM-PCA: PCA of the NB Pearson residuals of these genes (same null model and theta as above)
P, V, var_ratio = residual_pca(Xk[:, hvg].tocsr(), N, p[hvg], lambda Y, N, p: pearson_residuals(Y, N, p, THETA))

# Signs are arbitrary: PC1 positive in proximal-tubule cells
P, V = orient(P, V, positive_in=(kept.azimuth == PT).values)
print(f"PC1 {var_ratio[0]:.1%}, PC2 {var_ratio[1]:.1%}; first 10 PCs {var_ratio[:10].sum():.0%}, first 50 {var_ratio[:50].sum():.0%}")
