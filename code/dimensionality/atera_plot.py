"""Plotting helpers for the Dimensionality post. Each plot_* function draws one figure and saves it twice, for the
site's light and dark themes, as <out>-light.png and <out>-dark.png (transparent background)."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import zarr
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize, to_rgba
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import ConnectionPatch, Rectangle
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from scipy.spatial import cKDTree
from scipy.stats import norm
from skimage.transform import warp

# Figures are saved to $ATERA_FIG_DIR (default: the working directory) as <out>-light.png / <out>-dark.png.
def _path(out, theme):
    d = os.environ.get("ATERA_FIG_DIR", ".")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{out}-{theme}.png")


# Display classes: types with >= MIN_CELLS QC-kept cells keep their Azimuth label; rarer labels,
# "Coarse Not Confidently Annotated" and "Unassigned" become Unannotated.
MIN_CELLS = 2000
COLORS = {
    "Renal epithelial cell - proximal tubules": "#E64B35", "Endothelial cell": "#3C5488",
    "Renal epithelial cell - Loop of Henle": "#F39B7F", "Macrophage": "#4DBBD5",
    "Renal epithelial cell - distal tubules": "#E7B800", "Fibroblast": "#00A087", "Pericyte": "#91D1C2",
    "T cell": "#7E57C2", "B cell": "#C39BD3", "Vascular smooth muscle cell": "#2E7D32", "Podocyte": "#DC0000",
    "Type A intercalated cell": "#B5651D", "Type B intercalated cell": "#8C510A", "Dendritic cell": "#0E7C9A",
    "Red blood cell": "#7E6148", "Unannotated": "#A6A6A6", "QC filtered": "#F3F3F3"}
THEMES = {"light": "black", "dark": "white"}
# One set of type sizes for every figure in the post (points). The post shows each figure at a width proportional
# to its size in inches (16 in = the full text column), so text appears the same size in every figure.
FS, FS_TITLE, FS_SMALL, FS_LETTER = 11, 12, 10, 14
W = 12              # width of every full-width figure (in), the same as the cell-type figure
STRIDE = 7          # whole-slide render: every 7th mask pixel (~1.5 µm)


def open_zip(path):
    return zarr.open_group(zarr.storage.ZipStore(str(path), mode="r"), mode="r")


def categorical(grp):
    return np.array(grp["categories"][:].tolist(), dtype=object)[grp["codes"][:]]


def _labels(cells):
    n_kept = cells.loc[cells.kept, "azimuth"].value_counts()
    shown = [t for t in n_kept.index if n_kept[t] >= MIN_CELLS and t in COLORS]
    label = np.where(cells["azimuth"].isin(shown), cells["azimuth"], "Unannotated")
    label[~cells["kept"].values] = "QC filtered"
    order = [t for t in COLORS if t in shown] + ["Unannotated", "QC filtered"]
    return np.array([to_rgba(COLORS[t]) for t in label], np.float32), order


def _label_to_row(mask, cells, um_per_px):
    """Mask labels are not cell-table rows: match each mask label to the nearest cell centroid (<= 3 µm).
    Also returns a strided copy of the mask for the whole-slide panel."""
    H, W = mask.shape
    n = 1 << 20
    sum_r, sum_c, area, strided = np.zeros(n), np.zeros(n), np.zeros(n), []
    for r0 in range(0, H, 1036):
        blk = np.asarray(mask[r0:r0 + 1036])
        lab = blk.ravel()
        area += np.bincount(lab, minlength=n)[:n]
        sum_r += np.bincount(lab, np.repeat(np.arange(r0, r0 + blk.shape[0], dtype=float), W), minlength=n)[:n]
        sum_c += np.bincount(lab, np.tile(np.arange(W, dtype=float), blk.shape[0]), minlength=n)[:n]
        strided.append(blk[(-r0) % STRIDE::STRIDE, ::STRIDE])
    labels = np.flatnonzero(area[1:]) + 1
    xy = np.c_[sum_c[labels] / area[labels] + 0.5, sum_r[labels] / area[labels] + 0.5] * um_per_px
    dist, row = cKDTree(cells[["x_um", "y_um"]].values).query(xy)
    lut = np.full(labels.max() + 1, -1)
    lut[labels[dist <= 3]] = row[dist <= 3]
    return lut, np.vstack(strided)


def _paint(lab_img, lut, rgba, outline=False):
    inside = lab_img < len(lut)
    rows = np.where(inside, lut[np.where(inside, lab_img, 0)], -1)
    img = np.zeros((*lab_img.shape, 4), np.float32)          # transparent background
    img[rows >= 0] = rgba[rows[rows >= 0]]
    if outline:                                              # white cell edges
        edge = np.zeros(lab_img.shape, bool)
        edge[:-1] |= lab_img[:-1] != lab_img[1:]
        edge[:, :-1] |= lab_img[:, :-1] != lab_img[:, 1:]
        img[edge & (rows >= 0)] = (1, 1, 1, 1)
    return img


def _he_in_atera(he_tif, to_he, box, um_per_px, level):
    """H&E pyramid level warped into the Atera µm frame (10x alignment)."""
    x0, x1, y0, y1 = box
    with tifffile.TiffFile(he_tif) as t:
        img = t.series[0].levels[level].asarray()
        scale = t.series[0].levels[0].shape[1] / img.shape[1]
    out_hw = (int((y1 - y0) / um_per_px), int((x1 - x0) / um_per_px))

    def inverse_map(cr):
        um = np.c_[cr[:, 0] * um_per_px + x0, cr[:, 1] * um_per_px + y0, np.ones(len(cr))]
        return (um @ to_he.T)[:, :2] / scale

    rgb = warp(img, inverse_map, output_shape=out_hw, order=1, cval=1)
    covered = warp(np.ones(img.shape[:2]), inverse_map, output_shape=out_hw, order=0, cval=0)
    rgba = np.dstack([rgb, covered]).astype(np.float32)      # transparent outside the scanned image
    return rgba, (x0, x0 + out_hw[1] * um_per_px, y0 + out_hw[0] * um_per_px, y0)


def _frame(ax, b, bar_um, ink):
    """Axes limits = box b; scale bar centred-left just below the panel."""
    ax.set_xlim(b[0], b[1]); ax.set_ylim(b[3], b[2]); ax.set_aspect("equal"); ax.axis("off")
    h = b[3] - b[2]
    x, y = b[0] + 0.02 * (b[1] - b[0]), b[3] + 0.04 * h
    ax.plot([x, x + bar_um], [y, y], color=ink, lw=2, solid_capstyle="butt", clip_on=False)
    ax.text(x + bar_um + 0.015 * (b[1] - b[0]), y, f"{bar_um / 1000:g} mm" if bar_um >= 1000 else f"{bar_um} µm",
            ha="left", va="center", fontsize=FS_SMALL, color=ink, clip_on=False)


def plot_celltypes(cells, data_dir, out):
    data = Path(data_dir)
    um_per_px = json.load(open(data / "outs" / "experiment.spatial"))["pixel_size"]
    he_tif = data / "Atera_v1_WTA_Kidney_non_diseased_FFPE_he_image.ome.tif"
    to_he = (np.linalg.inv(np.loadtxt(data / "Atera_v1_WTA_Kidney_non_diseased_FFPE_he_imagealignment.csv",
                                      delimiter=",")) @ np.diag([1 / um_per_px, 1 / um_per_px, 1]))
    rgba, order = _labels(cells)
    mask = open_zip(data / "outs" / "cells.zarr.zip")["masks/1"]
    lut, whole_mask = _label_to_row(mask, cells, um_per_px)

    k = cells[cells.kept]
    box = (k.x_um.min() - 80, k.x_um.max() + 80, k.y_um.min() - 80, k.y_um.max() + 80)
    cx, cy = k.x_um.median(), k.y_um.median()
    zoom = (cx - 500, cx + 500, cy - 500, cy + 500)
    c0, c1, r0, r1 = (int(v / um_per_px) for v in zoom)
    zoom_mask = np.asarray(mask[r0:r1, c0:c1])
    imgs = {
        "he": _he_in_atera(he_tif, to_he, box, 2.0, level=2),
        "cells": (_paint(whole_mask, lut, rgba),
                  (0, whole_mask.shape[1] * STRIDE * um_per_px, whole_mask.shape[0] * STRIDE * um_per_px, 0)),
        "he_zoom": _he_in_atera(he_tif, to_he, zoom, 0.5, level=1),
        "cells_zoom": (_paint(zoom_mask, lut, rgba, outline=True),
                       (c0 * um_per_px, c1 * um_per_px, r1 * um_per_px, r0 * um_per_px)),
    }

    # Panels placed in inches so both rows start at the same left edge: the two whole-section panels on top,
    # the two 1 mm zooms (smaller) and the legend below
    aspect = (box[3] - box[2]) / (box[1] - box[0])                 # height / width
    fw, gap, title, bar, z = 12, 0.35, 0.4, 0.55, 3.4
    wt = (fw - gap) / 2
    ht = wt * aspect
    fh = title + ht + bar + z + bar

    def draw(fig, ink):
        for x, key, name, box_ink in [(0, "he", "H&E", "black"),
                                      (wt + gap, "cells", "Atera, annotated with pan-human Azimuth v1.0.0", ink)]:
            ax = _put(fig, fw, fh, x, title, wt, ht)
            img, ext = imgs[key]
            ax.imshow(img, extent=ext, interpolation="nearest" if key == "cells" else "antialiased")
            _frame(ax, box, 1000, ink)
            ax.set_title(name, loc="left", color=ink)
            _zoom_box(ax, zoom, box_ink)
            if key == "he":
                ax_he = ax
        y = title + ht + bar
        for i, key in enumerate(["he_zoom", "cells_zoom"]):
            ax = _put(fig, fw, fh, i * (z + gap), y, z, z)
            img, ext = imgs[key]
            ax.imshow(img, extent=ext, interpolation="nearest" if key == "cells_zoom" else "antialiased")
            _frame(ax, zoom, 200, ink)
            if key == "he_zoom":                                   # line from the zoom box to the zoom panel: black over
                for color, clip in [(ink, None), ("black", ax_he.bbox)]:         # the H&E like the box, ink below it
                    line = ConnectionPatch(xyA=((zoom[0] + zoom[1]) / 2, zoom[3]), coordsA=ax_he.transData,
                                           xyB=(0.5, 1), coordsB=ax.transAxes, color=color, lw=0.8)
                    fig.add_artist(line)
                    if clip is not None:
                        line.set_clip_on(True); line.set_clip_box(clip)
        ax = _put(fig, fw, fh, 2 * (z + gap), y, fw - 2 * (z + gap), z); ax.axis("off")
        handles = [Line2D([], [], marker="s", ls="", ms=8, mfc=COLORS[t], mec="#C8C8C8" if t == "QC filtered" else "none")
                   for t in order]
        ax.legend(handles, order, loc="center left", frameon=False, fontsize=FS, handletextpad=0.3, labelcolor=ink)
    _themed(out, (fw, fh), draw, layout=None)


# ---------------------------------------------------------------- simple charts (light and dark versions)
BLUE, CYAN, GREEN, RED, GREY = "#4A6FB5", "#4DBBD5", "#00A087", "#E64B35", "#9AA3A8"


def _themed(out, figsize, draw, fontsize=FS, dpi=200, layout="constrained"):
    """Calls draw(fig, ink) once per theme and saves <out>-light.png / <out>-dark.png (transparent)."""
    for theme, ink in THEMES.items():
        rc = {"font.family": "Arial", "font.size": FS, "mathtext.fontset": "custom",
              "mathtext.it": "Arial:italic", "mathtext.rm": "Arial", "text.color": ink, "axes.labelcolor": ink,
              "axes.edgecolor": ink, "xtick.color": ink, "ytick.color": ink,
              "axes.spines.top": False, "axes.spines.right": False, "axes.facecolor": "none",
              "axes.titlesize": FS_TITLE, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL,
              "ytick.labelsize": FS_SMALL, "legend.fontsize": FS_SMALL, "legend.title_fontsize": FS_SMALL}
        with plt.rc_context(rc):
            fig = plt.figure(figsize=figsize, layout=layout)
            fig.patch.set_alpha(0)
            draw(fig, ink)
            fig.savefig(_path(out, theme), dpi=dpi, transparent=True, bbox_inches="tight", pad_inches=0.05,
                        metadata={"Software": None})
            pdf_dir = os.environ.get("ATERA_PDF_DIR")         # optional: a PDF copy of the light version
            if pdf_dir and theme == "light":
                os.makedirs(pdf_dir, exist_ok=True)
                fig.savefig(os.path.join(pdf_dir, f"{out}.pdf"), dpi=300, bbox_inches="tight", pad_inches=0.05)
                print("saved", os.path.join(pdf_dir, f"{out}.pdf"))
            plt.close(fig)
        print("saved", _path(out, theme))


def _corner_axes(ax, ink, labels, length=0.14, fontsize=FS, o=-0.035):
    """No frame or ticks: two short arrows in the lower-left corner, just outside the data area (offset o, in axes
    fractions), labelled (e.g. UMAP 1 / UMAP 2)."""
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    arrow = dict(xycoords="axes fraction", textcoords="axes fraction", annotation_clip=False,
                 arrowprops=dict(arrowstyle="-|>", lw=1.0, color=ink, shrinkA=0, shrinkB=0, mutation_scale=9))
    ax.annotate("", xy=(o + length, o), xytext=(o, o), **arrow)
    ax.annotate("", xy=(o, o + length), xytext=(o, o), **arrow)
    ax.text(o, o - 0.02, labels[0], transform=ax.transAxes, ha="left", va="top", fontsize=fontsize, color=ink)
    ax.text(o - 0.02, o, labels[1], transform=ax.transAxes, ha="right", va="bottom", rotation=90, fontsize=fontsize,
            color=ink)


def _median_line(ax, x, fmt):
    m = np.median(x)
    ax.axvline(m, color=RED, lw=1)
    ax.text(m, 0.98, f" median {fmt(m)}", transform=ax.get_xaxis_transform(), color=RED, va="top")


def _title_parts(ax, parts, italic, ink):
    """Left-aligned axes title built from pieces, some in italics (e.g. gene names, digits included)."""
    size = plt.rcParams["axes.titlesize"]
    box = HPacker(children=[TextArea(t, textprops=dict(color=ink, fontsize=size, style="italic" if i else "normal"))
                            for t, i in zip(parts, italic)], pad=0, sep=0)
    ax.add_artist(AnchoredOffsetbox(loc="lower left", child=box, bbox_to_anchor=(0, 1.0),
                                    bbox_transform=ax.transAxes, frameon=False, pad=0, borderpad=0.35))


def plot_transcript_counts(cells, det_frac, out):
    """a, b: transcripts and genes detected per cell; c: histogram over genes of the % of cells that detect each."""
    def draw(fig, ink):
        axs = fig.subplots(1, 3)
        panels = [(np.log10(cells.n_count), BLUE, "log10 transcripts per cell", "Transcripts per cell"),
                  (np.log10(cells.n_feature), CYAN, "log10 genes per cell", "Genes detected per cell")]
        for ax, (x, col, xl, title) in zip(axs, panels):
            ax.hist(x, bins=100, color=col, lw=0)
            _median_line(ax, x, lambda m: f"{10 ** m:,.0f}")
            ax.set_xlabel(xl); ax.set_ylabel("cells"); ax.set_title(title, loc="left")
        ax = axs[2]
        pct = 100 * np.asarray(det_frac)
        top = 10 * np.ceil(pct.max() / 10)
        ax.hist(pct, bins=np.arange(0, top + 1, 1), color=GREY, lw=0)
        ax.hist(pct[pct < 5], bins=np.arange(0, 6, 1), color=RED, lw=0)
        ax.set_xlim(0, top)
        ax.set_xlabel("% of cells in which the gene is detected"); ax.set_ylabel("genes")
        ax.set_title("Cells detecting each gene", loc="left")
        ax.text(0.98, 0.95, f"{(pct < 5).mean():.0%} of {len(pct):,} genes:\ndetected in < 5% of cells",
                transform=ax.transAxes, ha="right", va="top", color=RED)
        for ax, letter in zip(axs, "abc"):
            ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight="bold", ha="right")
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    _themed(out, (W, 3.6), draw)


def plot_mean_variance(mean, var, theta, out):
    """Gene mean vs variance of raw counts, with the Poisson and negative binomial expectations."""
    def draw(fig, ink):
        ax = fig.subplots()
        ok = mean > 0
        ax.loglog(mean[ok], var[ok], ".", ms=2.5, color=BLUE, alpha=0.6, rasterized=True, mec="none")
        xx = np.logspace(np.log10(mean[ok].min()), np.log10(mean.max()), 100)
        ax.plot(xx, xx, color=RED, lw=1.5, label="Poisson: variance = mean")
        ax.plot(xx, xx + xx ** 2 / theta, color=GREEN, lw=1.5, label="NB: mean + mean²/θ")
        ax.set_xlabel("mean count per cell"); ax.set_ylabel("variance")
        ax.set_title("Raw counts: gene mean vs variance", loc="left")
        ax.legend(frameon=False, labelcolor=ink, loc="upper left")
    _themed(out, (5.6, 4.0), draw)


# ---------------------------------------------------------------- PCs: scatter plots and tissue maps
def _celltype_colors(cells):
    """Same classes and colours as the cell-type figure (rare or unconfident labels -> Unannotated)."""
    n = cells["azimuth"].value_counts()
    shown = [t for t in COLORS if t in n.index and n[t] >= MIN_CELLS]
    label = np.where(cells["azimuth"].isin(shown), cells["azimuth"], "Unannotated")
    return label, shown + ["Unannotated"]


def _tissue(cells, data_dir):
    """Cell-segmentation masks for the whole section (strided) and the 1 mm zoom, with their extents."""
    data = Path(data_dir)
    um_per_px = json.load(open(data / "outs" / "experiment.spatial"))["pixel_size"]
    mask = open_zip(data / "outs" / "cells.zarr.zip")["masks/1"]
    lut, whole_mask = _label_to_row(mask, cells, um_per_px)
    k = cells[cells.kept]
    box = (k.x_um.min() - 80, k.x_um.max() + 80, k.y_um.min() - 80, k.y_um.max() + 80)
    cx, cy = k.x_um.median(), k.y_um.median()
    zoom = (cx - 500, cx + 500, cy - 500, cy + 500)
    c0, c1, r0, r1 = (int(v / um_per_px) for v in zoom)
    return dict(lut=lut, whole_mask=whole_mask, zoom_mask=np.asarray(mask[r0:r1, c0:c1]), box=box, zoom=zoom,
                whole_ext=(0, whole_mask.shape[1] * STRIDE * um_per_px, whole_mask.shape[0] * STRIDE * um_per_px, 0),
                zoom_ext=(c0 * um_per_px, c1 * um_per_px, r1 * um_per_px, r0 * um_per_px))


# ---------------------------------------------------------------- PC correlations
# ---------------------------------------------------------------- NMF factors
def _top_genes(H, genes, i, n):
    return [str(genes[j]) for j in np.argsort(-H[i])[:n]]


def plot_nmf_factors(W, H, genes, cells, out, n_genes=5, size=None):
    """Left: mean usage of each factor per cell type (each factor scaled to its maximum). Right: a table of each
    factor's main cell type (highest mean usage) and its top-weighted genes."""
    label, order = _celltype_colors(cells)
    order = [t for t in order if t != "Unannotated"]
    M = np.array([W[label == t].mean(axis=0) for t in order])
    main = [order[i] for i in M.argmax(axis=0)]                          # each factor's main cell type
    order = [order[i] for i in np.argsort(np.argmax(M / M.max(axis=0), axis=1), kind="stable")] + ["Unannotated"]
    M = np.array([W[label == t].mean(axis=0) for t in order])           # rows follow the factor they use most
    M = M / M.max(axis=0)
    K = W.shape[1]
    cmap = plt.get_cmap("viridis")

    # Placed in inches: row labels | heatmap | colour bar | table
    cell, lab, title = 0.26, 2.2, 0.75
    hw, hh = K * cell, len(order) * cell
    x_cb = lab + hw + 0.12
    x_tab, tab_w = x_cb + 0.85, 5.7
    fw, fh = x_tab + tab_w, title + hh + 0.1
    cols = (0, 0.55, 2.4)                                                # table columns: factor, cell type, genes

    def draw(fig, ink):
        ax = _put(fig, fw, fh, lab, title, hw, hh)
        ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_yticks(range(len(order)), [_short(t) for t in order])
        ax.set_xticks(range(K), [f"F{i + 1}" for i in range(K)], fontsize=FS_SMALL - 1)
        ax.xaxis.tick_top(); ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("Mean factor usage by cell type", loc="left", pad=24)
        cb = fig.colorbar(ScalarMappable(Normalize(0, 1), cmap), cax=_put(fig, fw, fh, x_cb, title + 0.2 * hh, 0.12, 0.6 * hh),
                          ticks=[0, 0.5, 1])
        cb.set_label("usage (scaled to\neach factor's maximum)"); cb.outline.set_edgecolor(ink)

        t = _put(fig, fw, fh, x_tab, title, tab_w, hh); t.axis("off")
        t.set_xlim(0, tab_w); t.set_ylim(K - 0.5, -1.4)
        for x, h in zip(cols, ["Factor", "Main cell type", f"Top {n_genes} genes"]):
            t.text(x, -1, h, ha="left", va="center", fontweight="bold", color=ink)
        t.plot([0, tab_w], [-0.5, -0.5], color=ink, lw=0.8)
        for i in range(K):
            t.plot(cols[0] + 0.06, i, "s", ms=7, mfc=COLORS[main[i]], mec="none")
            t.text(cols[0] + 0.2, i, f"F{i + 1}", ha="left", va="center", color=ink)
            t.text(cols[1], i, _short(main[i]), ha="left", va="center", fontsize=FS_SMALL, color=ink)
            t.text(cols[2], i, ", ".join(_top_genes(H, genes, i, n_genes)), ha="left", va="center", style="italic",
                   fontsize=FS_SMALL, color=ink)
            if i < K - 1:
                t.plot([0, tab_w], [i + 0.5, i + 0.5], color=ink, lw=0.3, alpha=0.3)
        t.set_title("Each factor's main cell type and top genes", loc="left", pad=24)
    _themed(out, size or (fw, fh), draw, fontsize=11, layout=None)


def _factor_celltypes(W, cells):
    """For each factor, the annotated cell type with the highest mean usage."""
    label, order = _celltype_colors(cells)
    order = [t for t in order if t != "Unannotated"]
    M = np.array([W[label == t].mean(axis=0) for t in order])
    return [order[i] for i in M.argmax(axis=0)]


def plot_scree(var, label, out, n=50, color=BLUE, ylim=None, cum_ylim=None, size=(W, 3.6)):
    """Scree plot: (a) % of total variance explained by each of the first n PCs, (b) cumulative %.
    y-limits are scaled to the data unless given."""
    v = 100 * np.asarray(var, dtype=float)[:n]
    k = np.arange(1, len(v) + 1)

    def draw(fig, ink):
        axs = fig.subplots(1, 2)
        ax = axs[0]
        ax.bar(k, v, width=0.8, color=color, lw=0)
        ax.set_xlim(0.2, n + 0.8); ax.set_ylim(*(ylim or (0, 1.2 * v[0])))
        ax.set_xlabel("PC"); ax.set_ylabel("% of total variance")
        ax.set_title(label, loc="left")
        ax.text(1.8, v[0], f"PC1 {v[0]:.1f}%", va="center", color=ink)
        ax = axs[1]
        c = np.cumsum(v)
        ax.plot(k, c, "o-", color=color, ms=3, lw=1.5)
        ax.set_xlim(0, n + 1); ax.set_ylim(*(cum_ylim or (0, min(100, 1.15 * c[-1]))))
        for m in (10, n):
            ax.annotate(f"{c[m - 1]:.0f}% by PC{m}", (m, c[m - 1]), xytext=(4, -10) if m < n else (0, -12),
                        textcoords="offset points", ha="left" if m < n else "right", va="top", color=ink)
        ax.set_xlabel("number of PCs"); ax.set_ylabel("cumulative % of total variance")
        ax.set_title("Cumulative variance explained", loc="left")
        for ax, letter in zip(axs, "ab"):
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight="bold", ha="right")
    _themed(out, size, draw, fontsize=11)


def plot_nmf_k(ks, stability, error, out, chosen=None):
    """Consensus-NMF diagnostics across k: stability (silhouette of the clustered replicate programs) and
    relative reconstruction error; the chosen k is marked."""
    def draw(fig, ink):
        axs = fig.subplots(1, 2)
        for ax, y, col, yl, title in [(axs[0], stability, BLUE, "silhouette score", "Stability across 20 runs"),
                                      (axs[1], error, RED, "relative reconstruction error", "Reconstruction error")]:
            ax.plot(ks, y, "o-", color=col, ms=4, lw=1.5)
            ax.set_xlabel("number of factors, k"); ax.set_ylabel(yl); ax.set_title(title, loc="left")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if chosen is not None:
                ax.axvline(chosen, color=GREY, lw=1, ls="--")
                ax.text(chosen, 0.98, f" k = {chosen}", transform=ax.get_xaxis_transform(), va="top", color=ink)
        for ax, letter in zip(axs, "ab"):
            ax.text(-0.02, 1.08, letter, transform=ax.transAxes, fontsize=FS_LETTER, fontweight="bold", ha="right")
    _themed(out, (W, 3.6), draw, fontsize=11)


OTHER = "#E3E3E3"


def plot_pc_nmf_tissue(F, W_, H, genes, cells, data_dir, factors, out, clip=2.5, n_genes=3, pct=95,
                       highlight="Renal epithelial cell - proximal tubules"):
    """Top: PC1 on the whole section and the 1 mm zoom, and the highlighted cell type in the same zoom.
    Bottom: usage of the chosen NMF factors (1-based) in the same zoom, faint grey (no usage) to the colour of the
    factor's main cell type, scaled to each factor's `pct` percentile; keys in the last column.
    Every zoom panel has the same size; panels are placed in inches on a 4-column grid W inches wide."""
    T = _tissue(cells, data_dir)
    kept = cells.kept.values
    cmap = plt.get_cmap("RdBu_r")
    z = F[:, 0] / F[:, 0].std()
    rgba = np.zeros((len(cells), 4), np.float32)
    rgba[kept] = cmap((np.clip(z, -clip, clip) + clip) / (2 * clip))
    whole, zoomed = _paint(T["whole_mask"], T["lut"], rgba), _paint(T["zoom_mask"], T["lut"], rgba)
    label = np.where(cells["azimuth"].eq(highlight) & cells["kept"], "hi", "Other")
    ct_rgba = np.array([to_rgba(COLORS[highlight] if t == "hi" else OTHER) for t in label], np.float32)
    ct_zoom = _paint(T["zoom_mask"], T["lut"], ct_rgba, outline=True)
    types = _factor_celltypes(W_, cells[cells.kept])
    base = np.array(to_rgba(GREY))
    nmf = []
    for f in factors:
        u = np.clip(W_[:, f - 1] / np.percentile(W_[:, f - 1], pct), 0, 1)[:, None]
        col = np.array(to_rgba(COLORS[types[f - 1]]))
        r = np.zeros((len(cells), 4), np.float32)
        r[kept] = (1 - u) * base + u * col
        r[kept, 3] = 0.07 + 0.93 * u[:, 0]
        nmf.append(_paint(T["zoom_mask"], T["lut"], r))
    b, zoom = T["box"], T["zoom"]
    aspect = (b[1] - b[0]) / (b[3] - b[2])                          # whole-section width / height
    gap, title, bar = 0.35, 0.4, 0.55
    zp = (W - 3 * gap) / 4                                           # side of every zoom panel
    xs = [i * (zp + gap) for i in range(4)]
    y2 = title + zp + bar + title
    fh = y2 + zp + bar
    usage = LinearSegmentedColormap.from_list("usage", [to_rgba(GREY, 0.07), COLORS[highlight]])

    def draw(fig, ink):
        ax = _put(fig, W, fh, 0, title, min(zp * aspect, 2 * zp + gap), zp)
        ax.imshow(whole, extent=T["whole_ext"], interpolation="nearest"); _frame(ax, b, 1000, ink)
        _zoom_box(ax, zoom, ink)
        ax.set_title("NB Pearson-residual PCA: PC1", loc="left")
        ax_whole = ax
        for x, img, t in [(xs[2], zoomed, "PC1, 1 mm zoom"), (xs[3], ct_zoom, "Proximal-tubule cells")]:
            ax = _put(fig, W, fh, x, title, zp, zp)
            ax.imshow(img, extent=T["zoom_ext"], interpolation="nearest"); _frame(ax, zoom, 200, ink)
            ax.set_title(t, loc="left")
            if x == xs[2]:                                         # line from the zoom box to the zoom panel
                fig.add_artist(ConnectionPatch(xyA=(zoom[1], (zoom[2] + zoom[3]) / 2), coordsA=ax_whole.transData,
                                               xyB=(0, 0.5), coordsB=ax.transAxes, color=ink, lw=0.8))
        for i, (f, img) in enumerate(zip(factors, nmf)):
            ax = _put(fig, W, fh, xs[i], y2, zp, zp)
            ax.imshow(img, extent=T["zoom_ext"], interpolation="nearest"); _frame(ax, zoom, 200, ink)
            _title_parts(ax, [f"NMF F{f}:  ", ", ".join(_top_genes(H, genes, f - 1, n_genes))], [False, True], ink)
        x = xs[len(factors)] + 0.1
        for k, (cm, lims, lab, ticks) in enumerate([(cmap, (-clip, clip), "PC1 score (SD units)", [-2, 0, 2]),
                                                    (usage, (0, 1), "NMF factor usage\n(scaled to its 95th percentile)", [0, 1])]):
            cax = _put(fig, W, fh, x, y2 + 0.25 + k * 1.05, zp - 0.3, 0.13)
            cb = fig.colorbar(ScalarMappable(Normalize(*lims), cm), cax=cax, orientation="horizontal", ticks=ticks)
            cb.set_label(lab); cb.outline.set_edgecolor(ink)
    _themed(out, (W, fh), draw, layout=None)


# ---------------------------------------------------------------- H&E tissue mask and patches
def plot_tissue_patches(thumb, mask, otsu, kept, scale, patch_px, um_per_px, out, show_every=3, dpi=150):
    """H&E | Otsu tissue mask | kept tiles, on a pyramid level of the H&E (image px; level 0 = scale x).
    Writes <out>-light.png and <out>-dark.png; images are shown at every `show_every`-th pixel."""
    img = thumb[::show_every, ::show_every]
    tissue = mask[::show_every, ::show_every]
    ext = (0, thumb.shape[1], thumb.shape[0], 0)
    side = patch_px / scale
    px_um = um_per_px * scale

    def draw(fig, ink):
        axes = fig.subplots(1, 3)
        grey = np.zeros(tissue.shape + (4,), np.float32)
        grey[tissue] = to_rgba("#8C8C8C")
        titles = ["H&E", f"Tissue mask (Otsu on saturation, t = {otsu:.2f})",
                  f"{len(kept):,} tiles of {patch_px} × {patch_px} px ({patch_px * um_per_px:.0f} µm)"]
        for ax, title in zip(axes, titles):
            ax.set_title(title, loc="left", color=ink)
            ax.set_xlim(0, thumb.shape[1]); ax.set_ylim(thumb.shape[0], 0)
            ax.set_aspect("equal"); ax.axis("off")
        axes[0].imshow(img, extent=ext)
        axes[1].imshow(grey, extent=ext, interpolation="nearest")
        axes[2].imshow(img, extent=ext)
        rects = [Rectangle((x / scale, y / scale), side, side) for x, y in zip(kept.x0, kept.y0)]
        axes[2].add_collection(PatchCollection(rects, facecolor=to_rgba(CYAN, 0.25), edgecolor=CYAN, lw=0.3))
        bar = 2000 / px_um                                     # 2 mm scale bar under the first panel
        x, y = 0.03 * thumb.shape[1], 1.03 * thumb.shape[0]
        axes[0].plot([x, x + bar], [y, y], color=ink, lw=2, solid_capstyle="butt", clip_on=False)
        axes[0].text(x + bar + 0.03 * thumb.shape[1], y, "2 mm", va="center", fontsize=FS_SMALL, color=ink, clip_on=False)

    _themed(out, (W, 6.6), draw, dpi=dpi)


# ---------------------------------------------------------------- UNI2-h histology features
NAVY = "#3C5488"
DIV = LinearSegmentedColormap.from_list("npg_div", [NAVY, CYAN, "#F7F7F7", "#F39B7F", RED])
BLOCK_COLORS = [RED, CYAN, GREEN, NAVY, "#F39B7F", "#8491B4", "#91D1C2", "#DC0000"]


def _blocks_in_order(blocks, order):
    """Block labels renumbered 1..n in the order they appear along `order`, and the boundaries between them."""
    first = {}
    for b in blocks[order]:
        first.setdefault(b, len(first) + 1)
    bo = np.array([first[b] for b in blocks[order]])
    return bo, np.flatnonzero(np.diff(bo)) + 0.5


# ---------------------------------------------------------------- UNI2-h PCs: cell types, tissue, cross-modal
def celltype_labels(cells):
    """Each cell's display class (as in the cell-type figure: rare or unconfident labels -> Unannotated)."""
    return _celltype_colors(cells)[0]


def plot_tile_pcs_blocks(S, var, U, dominant, C, order, blocks, L, out, seed=0):
    """One row: tiles on UNI2-h PC1 vs PC2 and on a UMAP of the first 50 PCs (coloured by the most common Atera
    cell type in the tile), their legend, then the feature correlation heatmap cut into the dendrogram's blocks
    with a strip above showing each feature's block and its loading (r with the PC score) on the first PCs.
    Panels are placed in inches, so nothing overlaps."""
    names_all = [t for t in COLORS if t in set(dominant) and t not in ("Unannotated", "QC filtered")] + ["Unannotated", "No cells"]
    colors = {**COLORS, "No cells": "#D9D9D9"}
    counts = dominant.value_counts()
    names = [t for t in names_all if t in counts.index]
    idx = np.random.default_rng(seed).permutation(len(S))              # random draw order: no class on top
    c = [colors[t] for t in dominant.values[idx]]
    p, n_pc = len(order), L.shape[1]
    bo, edges = _blocks_in_order(blocks, order)
    strip = np.vstack([np.array([to_rgba(BLOCK_COLORS[b - 1]) for b in bo])[None]]
                      + [DIV((np.clip(L[order, k], -1, 1) + 1) / 2)[None] for k in range(n_pc)])

    top, gap, labw, sh = 0.45, 0.35, 0.55, 0.8         # title room, gap between panels, strip-label room, strip height
    legh = 0.2 * np.ceil(len(names) / 2) + 0.35        # legend under the scatters
    # strip + heatmap span the scatters and their legend; everything fits in W inches
    P = (W - 0.4 - 2 * gap - labw - 0.75 - (0.35 + legh - sh - 0.05)) / 3
    hh = P + 0.35 + legh - sh - 0.05
    x_umap = 0.4 + P + gap
    x_heat = x_umap + P + gap + labw
    fw, fh = W, top + P + 0.35 + legh

    def draw(fig, ink):
        for x, (a, b), title, labels in [
                (0.4, (S[idx, 0], S[idx, 1]), "UNI2-h PC1 vs PC2", (f"PC1 ({var[0]:.1%})", f"PC2 ({var[1]:.1%})")),
                (x_umap, (U[idx, 0], U[idx, 1]), "UNI2-h UMAP (first 50 PCs)", ("UMAP 1", "UMAP 2"))]:
            ax = _put(fig, fw, fh, x, top, P, P)
            ax.scatter(a, b, s=3, lw=0, c=c, rasterized=True)
            _corner_axes(ax, ink, labels)
            ax.set_title(title, loc="left")
        key = _put(fig, fw, fh, 0.4, top + P + 0.35, 2 * P + gap, 0.01); key.axis("off")   # legend hangs below
        handles = [Line2D([], [], marker="o", ls="", ms=6, mfc=colors[t], mec="none") for t in names]
        key.legend(handles, [f"{_short(t)} ({counts[t]:,})" for t in names], loc="upper left", frameon=False, ncol=2,
                   handletextpad=0.2, labelspacing=0.32, columnspacing=1.2, labelcolor=ink, borderaxespad=0,
                   title="Most common cell type in the patch", alignment="left")
        key.get_legend().get_title().set_color(ink)

        y_heat = top + sh + 0.05                                        # strip top aligns with the scatters' tops
        ax_s = _put(fig, fw, fh, x_heat, top, hh, sh)
        ax_s.imshow(strip, aspect="auto", interpolation="nearest")
        ax_s.set_yticks(range(n_pc + 1), ["block"] + [f"PC{k + 1}" for k in range(n_pc)], fontsize=FS_SMALL - 1)
        ax_s.set_xticks([]); ax_s.tick_params(length=0)
        for sp in ax_s.spines.values():
            sp.set_visible(False)
        for e in edges:
            ax_s.axvline(e, color="white", lw=0.8)
        for b in range(1, bo.max() + 1):
            ax_s.text(np.flatnonzero(bo == b).mean(), 0, str(b), ha="center", va="center", color="white",
                      fontsize=FS_SMALL - 1, fontweight="bold")
        ax_s.set_title("Feature blocks and PC loadings", loc="left")
        ax = _put(fig, fw, fh, x_heat, y_heat, hh, hh)
        im = ax.imshow(C[np.ix_(order, order)], cmap=DIV, vmin=-1, vmax=1, interpolation="nearest", aspect="auto")
        for e in edges:
            ax.axvline(e, color="#333333", lw=0.6); ax.axhline(e, color="#333333", lw=0.6)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(f"{p:,} features (clustered)")
        cb = fig.colorbar(im, cax=_put(fig, fw, fh, x_heat + hh + 0.12, y_heat + 0.2 * hh, 0.13, 0.6 * hh),
                          ticks=[-1, 0, 1])
        cb.set_label("Pearson r (heatmap)\nloading r (strip)"); cb.outline.set_edgecolor(ink)
    _themed(out, (fw, fh), draw, layout=None)


def _boxes(cells):
    """Whole-section box and the 1 mm zoom used throughout the post (µm)."""
    k = cells[cells.kept]
    box = (k.x_um.min() - 80, k.x_um.max() + 80, k.y_um.min() - 80, k.y_um.max() + 80)
    cx, cy = k.x_um.median(), k.y_um.median()
    return box, (cx - 500, cx + 500, cy - 500, cy + 500)


def _tiles_on(ax, tiles, values, side_um, cmap, clip, box, alpha=1.0):
    """Draws tiles as squares (side_um) at their Atera-frame centres, coloured by values in SD units.
    alpha < 1: semi-transparent tiles (e.g. over the H&E), drawn without edges so overlaps do not show as seams."""
    x0, x1, y0, y1 = box
    m = ((tiles.x_um > x0 - side_um) & (tiles.x_um < x1 + side_um) & (tiles.y_um > y0 - side_um)
         & (tiles.y_um < y1 + side_um)).values
    z = np.clip(values[m] / values.std(), -clip, clip)
    rects = [Rectangle((x - side_um / 2, y - side_um / 2), side_um, side_um) for x, y in zip(tiles.x_um[m], tiles.y_um[m])]
    rgba = cmap((z + clip) / (2 * clip))
    if alpha < 1:
        rgba[:, 3] = alpha
        ax.add_collection(PatchCollection(rects, facecolor=rgba, edgecolor="none", lw=0, antialiased=False))
    else:
        ax.add_collection(PatchCollection(rects, facecolor=rgba, edgecolor=rgba, lw=0.4))   # edges hide seams


def _zoom_box(ax, zoom, ink):
    ax.plot([zoom[0], zoom[1], zoom[1], zoom[0], zoom[0]], [zoom[2], zoom[2], zoom[3], zoom[3], zoom[2]], color=ink, lw=0.8)


def _he_whole_and_zoom(cells, data_dir):
    """The H&E warped into the Atera µm frame: whole section (2 µm/px) and the 1 mm zoom (0.5 µm/px)."""
    data = Path(data_dir)
    um_per_px = json.load(open(data / "outs" / "experiment.spatial"))["pixel_size"]
    he_tif = data / "Atera_v1_WTA_Kidney_non_diseased_FFPE_he_image.ome.tif"
    to_he = (np.linalg.inv(np.loadtxt(data / "Atera_v1_WTA_Kidney_non_diseased_FFPE_he_imagealignment.csv",
                                      delimiter=",")) @ np.diag([1 / um_per_px, 1 / um_per_px, 1]))
    box, zoom = _boxes(cells)
    return _he_in_atera(he_tif, to_he, box, 2.0, level=2), _he_in_atera(he_tif, to_he, zoom, 0.5, level=1)


OVERLAY_ALPHA = 0.5     # opacity of scores drawn over the H&E


def plot_tile_pc_tissue(S, var, tiles, side_um, cells, data_dir, comps, out, clip=2.5, titles=None):
    """H&E and tile PC scores on the whole section (top) and the 1 mm zoom (bottom); the scores are drawn
    semi-transparent over the H&E."""
    box, zoom = _boxes(cells)
    he, he_zoom = _he_whole_and_zoom(cells, data_dir)
    cmap = plt.get_cmap("RdBu_r")
    aspect = (box[3] - box[2]) / (box[1] - box[0])

    def draw(fig, ink):
        n = len(comps) + 1
        gs = fig.add_gridspec(2, n + 1, width_ratios=[1] * n + [0.035], height_ratios=[aspect, 1])
        for j in range(n):
            for r, (b, bar) in enumerate([(box, 1000), (zoom, 200)]):
                ax = fig.add_subplot(gs[r, j])
                img, ext = he if r == 0 else he_zoom
                ax.imshow(img, extent=ext)
                if j > 0:
                    _tiles_on(ax, tiles, S[:, comps[j - 1] - 1], side_um, cmap, clip, b, alpha=OVERLAY_ALPHA)
                _frame(ax, b, bar, ink)
                if r == 0:
                    _zoom_box(ax, zoom, ink)
                    k = comps[j - 1] - 1 if j else None
                    name = (titles[j - 1] if titles else f"UNI2-h PC{k + 1} ({var[k]:.1%})") if j else "H&E"
                    ax.set_title(name, loc="left")
        holder = fig.add_subplot(gs[:, -1]); holder.axis("off")
        cb = fig.colorbar(ScalarMappable(Normalize(-clip, clip), cmap), cax=holder.inset_axes([0, 0.27, 1, 0.46]))
        cb.set_label("score (SD units)"); cb.outline.set_edgecolor(ink)
    col = (W - 0.9) / (len(comps) + 1)
    _themed(out, (W, col * (1 + aspect) + 0.7), draw)


def plot_crossmodal_pc1(x, y, rho, P, S, tiles, side_um, cells, data_dir, out, expr_name, clip=2.5,
                        ec=1, hc=1):
    """Left (large): tile-mean expression PC `ec` against UNI2-h PC `hc` (hexbin, viridis). Right: the two components
    on the tissue, whole section and the 1 mm zoom (expression on the cell segmentation, histology on the tiles)."""
    T = _tissue(cells, data_dir)
    he = dict(zip(["whole", "zoom"], _he_whole_and_zoom(cells, data_dir)))
    cmap = plt.get_cmap("RdBu_r")
    z = P[:, ec - 1] / P[:, ec - 1].std()
    rgba = np.zeros((len(cells), 4), np.float32)
    rgba[cells.kept.values] = cmap((np.clip(z, -clip, clip) + clip) / (2 * clip))
    hist_name = f"UNI2-h PC{hc} (histology)"
    expr = {"whole": _paint(T["whole_mask"], T["lut"], rgba), "zoom": _paint(T["zoom_mask"], T["lut"], rgba)}
    box, zoom = T["box"], T["zoom"]
    aspect = (box[3] - box[2]) / (box[1] - box[0])
    wt = 2.65                                                        # width of each tissue column (in)

    def draw(fig, ink):
        gs = fig.add_gridspec(2, 4, width_ratios=[1.75, 1, 1, 0.05], height_ratios=[aspect, 1], wspace=0.06)
        ax = fig.add_subplot(gs[:, 0])
        hb = ax.hexbin(x, y, gridsize=60, bins="log", mincnt=1, lw=0, cmap="viridis")
        ax.set_box_aspect(1)
        ax.set_xlabel(hist_name); ax.set_ylabel(f"{expr_name} (expression, tile mean)")
        ax.set_title(f"Spearman ρ = {rho:.2f}\n({len(x):,} tiles with ≥ 5 cells)", loc="left")
        cb = fig.colorbar(hb, cax=ax.inset_axes([0.06, 0.6, 0.035, 0.32]))
        cb.set_label("tiles"); cb.outline.set_edgecolor(ink)
        for j, title in enumerate([f"{expr_name}", hist_name]):
            for r, (b, bar, key) in enumerate([(box, 1000, "whole"), (zoom, 200, "zoom")]):
                ax = fig.add_subplot(gs[r, j + 1])
                if j == 1:                                         # H&E under the histology PC only
                    ax.imshow(he[key][0], extent=he[key][1])
                if j == 0:
                    ax.imshow(expr[key], extent=T["whole_ext"] if key == "whole" else T["zoom_ext"], interpolation="nearest")
                else:
                    _tiles_on(ax, tiles, S[:, hc - 1], side_um, cmap, clip, b, alpha=OVERLAY_ALPHA)
                _frame(ax, b, bar, ink)
                if r == 0:
                    _zoom_box(ax, zoom, ink); ax.set_title(title, loc="left")
        holder = fig.add_subplot(gs[:, 3]); holder.axis("off")
        cb = fig.colorbar(ScalarMappable(Normalize(-clip, clip), cmap), cax=holder.inset_axes([0, 0.27, 1, 0.46]))
        cb.set_label("score (SD units)"); cb.outline.set_edgecolor(ink)
    _themed(out, (W, wt * (1 + aspect) + 0.9), draw)


# ---------------------------------------------------------------- Pearson residuals and their PCA
def _short(t):
    t = t.replace("Renal epithelial cell - ", "")
    return t[0].upper() + t[1:]


def plot_pc_loadings(load, genes, top_type, out, n=10, comp=1, scores=None, n_count=None, cells=None, rho=None,
                     n_show=40_000, seed=0):
    """Left: the n most positive and n most negative gene loadings on one PC as vertical bars (most positive on the
    left), each bar coloured by the cell type with the highest mean expression of that gene. Right: cells' PC scores
    against log10 transcripts per cell, coloured by cell type. One cell-type legend below."""
    o = np.argsort(-load)
    pick = np.r_[o[:n], o[-n:]]
    types = [top_type[g] for g in genes[pick]]
    label, order = _celltype_colors(cells)
    idx = np.random.default_rng(seed).choice(len(cells), min(n_show, len(cells)), replace=False)
    sw, top, ph, gap = 3.6, 0.45, 3.6, 0.9                  # scatter side, title room, panel height, gap
    bw = W - 0.6 - gap - sw                                   # bar chart width
    x_sc = 0.6 + bw + gap
    leg_rows = int(np.ceil(len(order) / 5))
    fh = top + ph + 1.25 + 0.24 * leg_rows

    def draw(fig, ink):
        ax = _put(fig, W, fh, x_sc, top, sw, ph)
        ax.scatter(scores[idx], np.log10(n_count[idx]), s=0.8, lw=0, rasterized=True,
                   c=[COLORS[t] for t in label[idx]])
        ax.set_xlim(*np.percentile(scores, [0.2, 99.8]))
        ax.set_xlabel(f"PC{comp}"); ax.set_ylabel("log10 transcripts per cell")
        ax.set_title(f"PC{comp} vs transcripts per cell" + (f" (Spearman ρ = {rho:.2f})" if rho is not None else ""),
                     loc="left")
        ax = _put(fig, W, fh, 0.6, top, bw, ph)
        xx = np.arange(len(pick))
        ax.bar(xx, load[pick], color=[COLORS.get(t, GREY) for t in types], width=0.75, lw=0)
        ax.set_xticks(xx, genes[pick], rotation=60, ha="right", rotation_mode="anchor", style="italic",
                      fontsize=FS_SMALL)
        ax.tick_params(axis="x", length=0)
        ax.axhline(0, color=ink, lw=0.8)
        ax.set_ylabel(f"loading on PC{comp}"); ax.set_xlim(-0.7, len(pick) - 0.3)
        ax.set_title(f"PC{comp}: top {n} positive and negative gene loadings\n(bars: cell type with the highest mean "
                     "expression of the gene)", loc="left")
        key = _put(fig, W, fh, 0.6, top + ph + 1.15, W - 0.6, 0.01); key.axis("off")
        handles = [Line2D([], [], marker="s", ls="", ms=7, mfc=COLORS[t], mec="none") for t in order]
        key.legend(handles, [_short(t) for t in order], loc="upper left", ncol=5, frameon=False, borderaxespad=0,
                   handletextpad=0.2, columnspacing=1.0, labelspacing=0.3, labelcolor=ink)
    _themed(out, (W, fh), draw, layout=None)


def _put(fig, fw, fh, x, top, w, h):
    """Axes placed in inches: x from the left edge, top from the top edge."""
    return fig.add_axes([x / fw, 1 - (top + h) / fh, w / fw, h / fh])


def plot_feature_values(Wsw, C, order, out):
    """(a) Histogram of the Shapiro-Wilk W of every feature, median marked.
    (b) Feature x feature correlation heatmap, features in clustered order. Panels placed in inches, same height."""
    p = len(order)
    h, top, wa = 3.7, 0.45, 5.2
    xb = 0.55 + wa + 1.0
    fh = top + h + 0.75

    def draw(fig, ink):
        ax = _put(fig, W, fh, 0.55, top, wa, h)
        ax.hist(Wsw, bins=np.linspace(Wsw.min(), 1, 60), color=CYAN, lw=0)
        ax.set_yscale("log")
        m = np.median(Wsw)
        ax.axvline(m, color=RED, lw=1)
        ax.text(m, 0.98, f"median W = {m:.3f} ", transform=ax.get_xaxis_transform(), color=RED, va="top", ha="right")
        ax.set_xlabel("Shapiro–Wilk W (1 = normal)"); ax.set_ylabel("features (log scale)")
        ax.set_title("Normality of each feature", loc="left")
        ax2 = _put(fig, W, fh, xb, top, h, h)
        im = ax2.imshow(C[np.ix_(order, order)], cmap=DIV, vmin=-1, vmax=1, interpolation="nearest", aspect="auto")
        ax2.set_xticks([]); ax2.set_yticks([])
        for sp in ax2.spines.values():
            sp.set_visible(False)
        ax2.set_xlabel(f"{p:,} features (clustered)"); ax2.set_ylabel(f"{p:,} features (clustered)")
        ax2.set_title("Feature × feature correlation", loc="left")
        cb = fig.colorbar(im, cax=_put(fig, W, fh, xb + h + 0.12, top + 0.2 * h, 0.13, 0.6 * h), ticks=[-1, 0, 1])
        cb.set_label("Pearson r"); cb.outline.set_edgecolor(ink)
        for a, letter in [(ax, "a"), (ax2, "b")]:
            a.text(-0.02, 1.03, letter, transform=a.transAxes, fontsize=FS_LETTER, fontweight="bold", ha="right",
                   va="bottom")
    _themed(out, (W, fh), draw, layout=None)


def plot_feature_shapes(X, sk, ku, examples, out):
    """(a) Skewness vs excess kurtosis of every feature, example features marked. (b) Histograms of the example
    features (standardized) with the normal curve; (c) their normal QQ plots.
    X: patches x features; examples: list of (title, feature index)."""
    top, sa, cw, gap, hh, vg = 0.45, 2.9, 1.65, 0.35, 1.65, 0.75
    x0 = 0.55 + sa + 0.85
    fh = top + 2 * hh + vg + 0.75
    lab = "ABCDEFGH"

    def draw(fig, ink):
        ax = _put(fig, W, fh, 0.55, top, sa, 2 * hh + vg)
        ax.scatter(sk, ku, s=6, c=GREY, lw=0, rasterized=True)
        for t, (title, j) in enumerate(examples):
            ax.scatter(sk[j], ku[j], s=40, facecolor="none", edgecolor=RED, lw=1.3)
            ax.annotate(lab[t], (sk[j], ku[j]), xytext=(5, 4), textcoords="offset points", color=RED,
                        fontweight="bold")
        ax.set_xlabel("skewness"); ax.set_ylabel("excess kurtosis (0 = normal)")
        ax.set_title("Shape of each feature", loc="left")
        q = norm.ppf((np.arange(1, len(X) + 1) - 0.5) / len(X))
        for t, (title, j) in enumerate(examples):
            z = (X[:, j] - X[:, j].mean()) / X[:, j].std()
            x = x0 + t * (cw + gap)
            a1 = _put(fig, W, fh, x, top, cw, hh)
            a1.hist(z, bins=60, density=True, color=CYAN, lw=0)
            g = np.linspace(z.min(), z.max(), 200)
            a1.plot(g, norm.pdf(g), color=ink, lw=1)
            a1.set_yticks([]); a1.spines["left"].set_visible(False)
            a1.set_title(f"{lab[t]}  {title}", loc="left", fontsize=FS)
            a1.text(0, -0.2, f"feature {j + 1}", transform=a1.transAxes, va="top", fontsize=FS_SMALL, color=ink)
            a2 = _put(fig, W, fh, x, top + hh + vg, cw, hh)
            a2.scatter(q, np.sort(z), s=3, c=CYAN, lw=0, rasterized=True)
            lim = [min(q.min(), z.min()), max(q.max(), z.max())]
            a2.plot(lim, lim, color=ink, lw=0.8)
            a2.set_xlabel("normal quantile", fontsize=FS_SMALL)
            if t == 0:
                a2.set_ylabel("feature quantile (z)", fontsize=FS_SMALL)
        for a, letter in [(ax, "a")]:
            a.text(-0.02, 1.01, letter, transform=a.transAxes, fontsize=FS_LETTER, fontweight="bold", ha="right",
                   va="bottom")
        fig.text((x0 - 0.15) / W, 1 - (top - 0.05) / fh, "b", fontsize=FS_LETTER, fontweight="bold", ha="right",
                 va="bottom")
        fig.text((x0 - 0.15) / W, 1 - (top + hh + vg - 0.05) / fh, "c", fontsize=FS_LETTER, fontweight="bold",
                 ha="right", va="bottom")
    _themed(out, (W, fh), draw, layout=None)


def plot_crossmodal_heatmap(R, hist_pcs, expr_pcs, n_tiles, out):
    """Spearman rho between tile-level histology PCs (rows) and tile-mean expression PCs (columns), annotated."""
    def draw(fig, ink):
        ax = fig.subplots()
        lim = max(0.3, np.abs(R).max())
        im = ax.imshow(R, cmap=DIV, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(expr_pcs)), [f"PC{k}" for k in expr_pcs])
        ax.set_yticks(range(len(hist_pcs)), [f"UNI2-h PC{k}" for k in hist_pcs])
        ax.tick_params(length=0); ax.xaxis.tick_top()
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i in range(R.shape[0]):
            for j in range(R.shape[1]):
                ax.text(j, i, f"{R[i, j]:.2f}", ha="center", va="center", fontsize=FS_SMALL,
                        color="white" if abs(R[i, j]) > 0.6 * lim else "black")
        ax.set_xlabel("Expression PCs (NB Pearson residuals, tile mean)")
        ax.set_title(f"Spearman ρ across {n_tiles:,} tiles", loc="left", pad=28)
        cb = fig.colorbar(im, cax=ax.inset_axes([1.015, 0.1, 0.012, 0.8]))
        cb.set_label("Spearman ρ"); cb.outline.set_edgecolor(ink)
    _themed(out, (W, 0.62 * len(hist_pcs) + 1.0), draw)


def plot_pc12_umap(F, U, cells, out, n_show=40_000, seed=0, var=None):
    """Top row: UMAP of the PCs; bottom row: PC1 vs PC2. Columns colour the cells by cell type, by the fraction of
    genes with zero counts and by log10 transcripts per cell (a random n_show cells, in random order).
    var: share of variance per PC, shown in the PC axis labels. Axes are two short arrows in the lower-left corner."""
    idx = np.random.default_rng(seed).choice(len(cells), n_show, replace=False)
    label, order = _celltype_colors(cells)
    sub = cells.iloc[idx]
    cmap = plt.get_cmap("viridis")
    panels = [("cell type", np.array([to_rgba(COLORS[t]) for t in label[idx]]), None)]
    for name, v in [("fraction of genes with zero counts", sub.zero_frac.values),
                    ("log10 transcripts per cell", np.log10(sub.n_count.values))]:
        lo, hi = np.percentile(v, [1, 99])
        panels.append((name, cmap(np.clip((v - lo) / (hi - lo), 0, 1)), (lo, hi)))
    pc = ["PC1", "PC2"] if var is None else [f"PC1 ({var[0]:.1%})", f"PC2 ({var[1]:.1%})"]
    rows = [(U[idx, 0], U[idx, 1], "UMAP 1", "UMAP 2", False), (F[idx, 0], F[idx, 1], *pc, True)]

    def draw(fig, ink):
        fig.get_layout_engine().set(h_pad=0.3)                     # room between the rows' axis labels and titles
        gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.38])
        for r, (x, y, xl, yl, pca) in enumerate(rows):
            for j, (name, c, rng) in enumerate(panels):
                ax = fig.add_subplot(gs[r, j])
                ax.scatter(x, y, s=0.8, c=c, lw=0, rasterized=True)
                if pca:
                    ax.set_xlim(*np.percentile(x, [0.2, 99.8])); ax.set_ylim(*np.percentile(y, [0.2, 99.8]))
                _corner_axes(ax, ink, (xl, yl)); ax.set_box_aspect(1)
                ax.set_title(name[0].upper() + name[1:], loc="left")
        for j, (name, c, rng) in enumerate(panels):
            key = fig.add_subplot(gs[2, j]); key.axis("off")
            if rng is None:
                handles = [Line2D([], [], marker="s", ls="", ms=7, mfc=COLORS[t], mec="none") for t in order]
                key.legend(handles, [_short(t) for t in order], loc="upper left", ncol=2, frameon=False,
                           handletextpad=0.2, columnspacing=0.8, labelspacing=0.3, labelcolor=ink)
            else:
                cax = key.inset_axes([0.1, 0.78, 0.8, 0.08])
                cb = fig.colorbar(ScalarMappable(Normalize(*rng), cmap), cax=cax, orientation="horizontal")
                cb.set_label(name); cb.outline.set_edgecolor(ink)
    _themed(out, (W, 10.0), draw, dpi=160)
