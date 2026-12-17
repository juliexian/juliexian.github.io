from umap import UMAP
from atera_plot import plot_tile_pcs_blocks
from atera_utils import assign_tiles, he_alignment, summarize_tiles

# Each QC-kept cell's H&E tile (from 10x's image alignment), and per tile: cells, proximal-tubule fraction,
# most common cell type
to_he = he_alignment(DATA)
tiles = patches[patches.kept].reset_index(drop=True)          # rows match the rows of F
kept["tile"] = assign_tiles(kept, tiles, to_he, PATCH_PX)
tiles = summarize_tiles(tiles, kept)
print(f"{(kept.tile >= 0).sum():,} of {len(kept):,} cells fall in a kept tile; median {tiles.n_cells.median():.0f} cells per tile")

# Standard PCA of the features (centred, not scaled): variance explained and the first 5 PCs' tile scores
Xc = F - F.mean(axis=0)
_, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
var = sv ** 2 / (sv ** 2).sum()
S = Xc @ Vt[:5].T
S *= np.sign([np.corrcoef(S[:, k], tiles.pt_frac)[0, 1] for k in range(5)])   # tiles with more proximal tubule: +

# Each feature's loading on a PC, as the correlation between the feature and the PC score
L = Z.T @ ((S - S.mean(axis=0)) / S.std(axis=0)) / len(Z)

# UMAP of the tiles from their first 50 PC scores (15 nearest neighbours)
U_tiles = UMAP(n_neighbors=15, random_state=0).fit_transform(Xc @ Vt[:50].T)

plot_tile_pcs_blocks(S, var, U_tiles, tiles.dominant, C, order, blocks, L, out="atera-uni2-pcs")
