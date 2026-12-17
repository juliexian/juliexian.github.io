from scipy.stats import spearmanr
from atera_plot import plot_pc12_umap

# Fraction of genes with zero counts in each cell
kept["zero_frac"] = 1 - kept.n_feature / Xk.shape[1]

# UMAP of all cells from their 50 PC scores (15 nearest neighbours), for a nonlinear view of the same space
u = ad.AnnData(np.zeros((len(kept), 0), np.float32), obsm={"X_pca": P})
sc.pp.neighbors(u, n_neighbors=15, use_rep="X_pca", random_state=0)
sc.tl.umap(u, random_state=0)
U = u.obsm["X_umap"]

# Top row UMAP, bottom row PC1 vs PC2; cells coloured by cell type, zero fraction and transcripts per cell
plot_pc12_umap(P, U, kept, out="atera-pr-pcs", var=var_ratio)

# How strongly do the first PCs follow transcripts per cell and the zero fraction? (Spearman rho)
for k in range(3):
    print(f"PC{k + 1}: rho with log10 transcripts per cell {spearmanr(P[:, k], kept.n_count).statistic:+.2f}, "
          f"with zero fraction {spearmanr(P[:, k], kept.zero_frac).statistic:+.2f}")

