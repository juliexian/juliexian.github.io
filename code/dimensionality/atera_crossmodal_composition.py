from scipy.stats import spearmanr
from atera_utils import tile_means

# How much of the match is tissue composition? Both PC1s against the fraction of proximal-tubule cells in a tile
hist_pc1, expr_pc1, pt_frac = S[use, 0], expr.loc[use, 0], tiles.pt_frac[use]
print(f"histology PC1 vs proximal-tubule fraction: rho = {spearmanr(hist_pc1, pt_frac).statistic:.2f}")
print(f"expression PC1 vs proximal-tubule fraction: rho = {spearmanr(expr_pc1, pt_frac).statistic:.2f}")

# Within tiles that are at least 80% proximal tubule: histology PC1 against expression PC1 and the NMF programs
pt_tiles = use[pt_frac >= 0.8]
print(f"{len(pt_tiles)} tiles; expression PC1: rho = {spearmanr(S[pt_tiles, 0], expr.loc[pt_tiles, 0]).statistic:.2f}")
usage = tile_means(W, kept)
for f in (1, 2, 6):
    print(f"F{f} usage: rho = {spearmanr(S[pt_tiles, 0], usage.loc[pt_tiles, f - 1]).statistic:.2f}")
