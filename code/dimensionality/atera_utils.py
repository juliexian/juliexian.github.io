"""Analysis helpers for the Dimensionality post: the mechanical steps (reading files, QC, tiling, chunked PCA,
consensus NMF), so that each code/atera_*.py script reads as a short sequence of named steps.
Plotting lives in atera_plot.py."""
import json

import numpy as np
import pandas as pd
import scipy.sparse as sp

from atera_plot import categorical, celltype_labels, open_zip

PT = "Renal epithelial cell - proximal tubules"


# ---------------------------------------------------------------- cells: counts, labels, QC
def load_cells(data):
    """Atera cell table: gene counts (cells x 18,049 genes, control probes dropped), centroids (µm), transcripts and
    genes per cell, and 10x's pan-human Azimuth label. Returns the zarr group, the count matrix and the table."""
    g = open_zip(f"{data}/outs/cell_feature_matrix.zarr.zip")
    X = sp.csr_matrix((g["X/data"][:], g["X/indices"][:], g["X/indptr"][:]), shape=tuple(g["X"].attrs["shape"]))
    X = X[:, categorical(g["var/feature_type"]) == "Gene Expression"]
    cells = pd.DataFrame({
        "x_um": g["obs/centroid_column"][:], "y_um": g["obs/centroid_row"][:],
        "n_count": np.asarray(X.sum(axis=1)).ravel(), "n_feature": X.getnnz(axis=1),
        "azimuth": categorical(g["obs/azimuth_coarse"]),
    })
    return g, X, cells


def mad_floor(x, n_mad=3):
    """Lower QC bound: n_mad median absolute deviations below the median, on log1p scale."""
    lx = np.log1p(x[x > 0])
    return np.expm1(np.median(lx) - n_mad * 1.4826 * np.median(np.abs(lx - np.median(lx))))


def qc_keep(cells):
    """Cells with transcripts and genes per cell both above their MAD floor."""
    return ((cells.n_count > 0) & (cells.n_count >= mad_floor(cells.n_count))
            & (cells.n_feature >= mad_floor(cells.n_feature)))


# ---------------------------------------------------------------- expression: PCA of Pearson residuals
def residual_pca(Xh, N, p, residuals, n_pcs=50, chunk=20_000):
    """PCA of a residual matrix built in chunks of cells: eigendecomposition of its gene x gene covariance.
    residuals(Y, N, p) turns a dense chunk of counts into residuals. Returns cell scores P, gene loadings V and
    each PC's share of the total variance."""
    n, k = Xh.shape
    G, s1 = np.zeros((k, k)), np.zeros(k)
    for s in range(0, n, chunk):
        r = residuals(Xh[s:s + chunk].toarray().astype(np.float64), N[s:s + chunk], p)
        G += r.T @ r; s1 += r.sum(axis=0)
    m = s1 / n
    evals, evecs = np.linalg.eigh((G - n * np.outer(m, m)) / (n - 1))
    evals, V = evals[::-1], evecs[:, ::-1][:, :n_pcs]
    P = np.vstack([(residuals(Xh[s:s + chunk].toarray().astype(np.float64), N[s:s + chunk], p) - m) @ V
                   for s in range(0, n, chunk)])
    return P, V, evals / evals.sum()


def orient(P, V, positive_in):
    """PC signs are arbitrary: PC1 positive in the cells of `positive_in`; every other PC with its
    largest-|loading| gene positive."""
    sign = np.sign(V[np.abs(V).argmax(axis=0), np.arange(V.shape[1])])
    sign[0] = np.sign(P[positive_in, 0].mean() - P[~positive_in, 0].mean())
    return P * sign, V * sign


# ---------------------------------------------------------------- expression: NMF
def consensus_nmf(Xs, k, n_runs=20, n_jobs=20):
    """Consensus NMF (Kotliar et al. 2019) for one k: run NMF n_runs times from random starts, cluster the
    n_runs x k gene-weight vectors (unit length) into k groups. Returns the stability (silhouette of that
    clustering, near 1 if every run finds the same programs) and the relative reconstruction error with the
    consensus programs (median of each group)."""
    from joblib import Parallel, delayed
    from sklearn.cluster import KMeans
    from sklearn.decomposition import NMF, non_negative_factorization
    from sklearn.metrics import silhouette_score

    fit = lambda seed: NMF(n_components=k, init="random", solver="cd", max_iter=400, random_state=seed).fit(Xs).components_
    H = np.vstack(Parallel(n_jobs=n_jobs)(delayed(fit)(seed) for seed in range(n_runs)))
    H = H / np.linalg.norm(H, axis=1, keepdims=True)
    groups = KMeans(k, n_init=10, random_state=0).fit_predict(H)
    Hc = np.array([np.median(H[groups == g], axis=0) for g in range(k)])
    W, _, _ = non_negative_factorization(Xs, H=Hc, n_components=k, update_H=False, solver="cd", max_iter=400)
    sq = Xs.multiply(Xs).sum() - 2 * ((Xs @ Hc.T) * W).sum() + ((W.T @ W) * (Hc @ Hc.T)).sum()
    return silhouette_score(H, groups), np.sqrt(sq / Xs.multiply(Xs).sum())


def nmf_programs(Xn, k, seed=0):
    """NMF with k factors on all cells. Gene weights scaled to sum to 1 per factor (cell usages absorb the scale);
    factors ordered by total usage. Returns W (cells x factors) and H (factors x genes)."""
    from sklearn.decomposition import NMF
    nmf = NMF(n_components=k, init="nndsvda", solver="cd", max_iter=400, random_state=seed)
    W, H = nmf.fit_transform(Xn), nmf.components_
    scale = H.sum(axis=1)
    H, W = H / scale[:, None], W * scale
    order = np.argsort(-W.sum(axis=0))
    return W[:, order], H[order]


# ---------------------------------------------------------------- H&E: tissue mask and tiles
def read_he(he_tif, level):
    """Full-resolution (level 0) size of the pyramidal H&E, and the image at a smaller pyramid level."""
    import tifffile
    with tifffile.TiffFile(he_tif) as t:
        levels = t.series[0].levels
        return levels[0].shape[:2], levels[level].asarray()


def tissue_mask(img):
    """Stained tissue is more saturated than the bright background: Otsu threshold on HSV saturation, then
    close small gaps. Returns the mask and the threshold."""
    from scipy.ndimage import binary_closing
    from skimage.color import rgb2hsv
    from skimage.filters import threshold_otsu
    sat = rgb2hsv(img)[:, :, 1]
    otsu = threshold_otsu(sat)
    return binary_closing(sat > otsu, structure=np.ones((3, 3))), otsu


def tile_grid(shape0, mask, scale, patch_px, min_tissue):
    """Non-overlapping patch_px tiles over the full-resolution image (shape0), each with its tissue fraction
    (mean of the mask over its footprint; the mask is `scale` times smaller) and whether it is kept."""
    H0, W0 = shape0
    rows, cols = np.meshgrid(np.arange(H0 // patch_px), np.arange(W0 // patch_px), indexing="ij")
    t = pd.DataFrame({"y0": rows.ravel() * patch_px, "x0": cols.ravel() * patch_px})
    integral = np.pad(mask.cumsum(0).cumsum(1), ((1, 0), (1, 0)))         # summed-area table
    r0, c0 = (t.y0 / scale).astype(int), (t.x0 / scale).astype(int)
    r1 = np.minimum(np.ceil((t.y0 + patch_px) / scale).astype(int), mask.shape[0])
    c1 = np.minimum(np.ceil((t.x0 + patch_px) / scale).astype(int), mask.shape[1])
    t["tissue_frac"] = (integral[r1, c1] - integral[r0, c1] - integral[r1, c0] + integral[r0, c0]) / ((r1 - r0) * (c1 - c0))
    t["kept"] = t.tissue_frac >= min_tissue
    return t


# ---------------------------------------------------------------- cells <-> tiles
def he_alignment(data):
    """3 x 3 transform from Atera µm to H&E pixels (10x's alignment: µm -> morphology-image px -> H&E px)."""
    um_per_px = json.load(open(f"{data}/outs/experiment.spatial"))["pixel_size"]
    A = np.loadtxt(f"{data}/Atera_v1_WTA_Kidney_non_diseased_FFPE_he_imagealignment.csv", delimiter=",")
    return np.linalg.inv(A) @ np.diag([1 / um_per_px, 1 / um_per_px, 1])


def assign_tiles(cells, tiles, to_he, patch_px):
    """Row of `tiles` containing each cell's centroid, or -1 for cells outside every kept tile."""
    xy = np.c_[cells.x_um, cells.y_um, np.ones(len(cells))] @ to_he.T
    tile_of = pd.Series(tiles.index, index=pd.MultiIndex.from_arrays([tiles.y0 // patch_px, tiles.x0 // patch_px]))
    rc = pd.MultiIndex.from_arrays([(xy[:, 1] // patch_px).astype(int), (xy[:, 0] // patch_px).astype(int)])
    return tile_of.reindex(rc).fillna(-1).astype(int).values


def summarize_tiles(tiles, cells):
    """Per tile: number of cells, fraction of proximal-tubule cells and the most common cell type."""
    inside = cells[cells.tile >= 0].assign(label=celltype_labels(cells)[cells.tile >= 0])
    by = inside.groupby("tile")
    tiles["n_cells"] = by.size().reindex(tiles.index, fill_value=0)
    tiles["pt_frac"] = by.azimuth.apply(lambda a: (a == PT).mean()).reindex(tiles.index, fill_value=0)
    tiles["dominant"] = by.label.agg(lambda s: s.value_counts().index[0]).reindex(tiles.index, fill_value="No cells")
    return tiles


def tile_centres_um(tiles, to_he, patch_px):
    """Tile centres in the Atera µm frame (inverse of the alignment), to draw tiles on the same axes as cells."""
    c = np.c_[tiles.x0 + patch_px / 2, tiles.y0 + patch_px / 2, np.ones(len(tiles))] @ np.linalg.inv(to_he).T
    return c[:, 0], c[:, 1]


def tile_means(values, cells):
    """Mean of each column of `values` (cells x k) over the cells in each tile."""
    inside = cells.tile >= 0
    return pd.DataFrame(values, index=cells.index)[inside].groupby(cells.tile[inside]).mean()
