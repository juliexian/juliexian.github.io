from scipy.stats import spearmanr
from atera_plot import plot_crossmodal_pc1
from atera_utils import tile_centres_um, tile_means

# Tile centres in the Atera µm frame, to draw the histology PCs on the same axes as the cells
tiles["x_um"], tiles["y_um"] = tile_centres_um(tiles, to_he, PATCH_PX)

# Expression PCs averaged over the cells in each tile; compare on tiles with at least 5 cells
expr = tile_means(P[:, :10], kept)
use = tiles.index[tiles.n_cells >= 5]
rho = spearmanr(S[use, 0], expr.loc[use, 0]).statistic
print(f"{len(use):,} tiles; Spearman rho between UNI2-h PC1 and tile-mean expression PC1: {rho:.2f}")

# The two PC1s against each other, and side by side on the tissue (cells for expression, tiles for histology)
plot_crossmodal_pc1(S[use, 0], expr.loc[use, 0].values, rho, P, S, tiles, PATCH_PX * UM_PER_PX,
                    cells, DATA, out="atera-crossmodal-pc1", expr_name="NB Pearson-residual PC1")
