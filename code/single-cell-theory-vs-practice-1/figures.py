"""Figures of the post (light and dark versions), from the results of the other scripts.

    python figures.py [figure ...]      # default: all; names as in FIGURES at the end

Written to assets/blog/single-cell-theory-vs-practice-1/, or to the folder in FIGURES_DIR."""

import os
import sys
from pathlib import Path

import anndata as ad
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from matplotlib.patheffects import withStroke
from scipy.optimize import linear_sum_assignment
from scipy.stats import gaussian_kde
from sklearn.neighbors import NearestNeighbors

from utils import DATA, HERE, METHODS, RESULTS, read_qumi

OUT = Path(os.environ.get("FIGURES_DIR", HERE.parents[1] / "assets/blog/single-cell-theory-vs-practice-1"))
OUT.mkdir(parents=True, exist_ok=True)
RES = RESULTS / "baseline"

FS, FS_TITLE, FS_SMALL, FS_LETTER, W = 11, 12, 10, 14, 12
BLUE, RED, GREY = "#4A6FB5", "#E64B35", "#9AA3A8"
AC, OC = "#D8692A", "#DE3A8A"
MS = list(METHODS)
NAME = {m: v[0] for m, v in METHODS.items()}
TUMOR = {
    "BCH1126": "#1F77B4",
    "BCH836": "#E6AB02",
    "BCH869": "#66A61E",
    "MUV1": "#A6761D",
    "MUV5": "#E41A1C",
    "MUV10": "#17BECF",
}
CLUSTER = ["#D55E00", "#F0B429", "#7A4B2A", "#2B6CB0", "#7CC4EE", "#17805F", "#9BD17A", "#7B52AB", "#E377C2"]
MORE = [
    "#8A8F94",
    "#00A6A6",
    "#A50F15",
    "#C7B8EA",
    "#5B7F00",
    "#F78FA7",
    "#5E81AC",
    "#8CE0C8",
    "#FFD92F",
]  # for more than 9 clusters
STEM, LIN = "stemness: OPC-shared − max(OC, AC)", "lineage: OC − AC score"

# Set per theme by themed(): INK, FADE (background points), COL (workflow colors), STATE (cell-state colors)
INK = FADE = COL = STATE = PAGE = None


def set_theme(t):
    global INK, FADE, COL, STATE, PAGE
    dark = t == "dark"
    INK, FADE = ("white", "#4A4F4E") if dark else ("black", "#D5D9DB")
    PAGE = "#1c1e1e" if dark else "#f8f9f8"  # halo of the gene names
    COL = dict(zip(MS, [INK, BLUE, "#7E57C2", "#C3AEE6"]))
    STATE = {
        "OPC-like-1": "#6A48B8" if dark else "#4B2E83",
        "OPC-like-2": "#8E7CC3",
        "OPC-like-3": "#C9C1E6",
        "AC-like": AC,
        "OC-like": OC,
        "MES-like": "#3C9D78",
        "G2M": "#F2F2F2" if dark else "#3F3F3F",
        "S": "#8C8C8C",
    }


def themed(out, size, draw):
    for t in ("light", "dark"):
        set_theme(t)
        rc = {
            "font.family": "Arial",
            "font.size": FS,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "none",
            "axes.titlesize": FS_TITLE,
            "axes.labelsize": FS,
            "xtick.labelsize": FS_SMALL,
            "ytick.labelsize": FS_SMALL,
            "legend.fontsize": FS_SMALL,
            "legend.frameon": False,
        }
        with plt.rc_context(rc):
            fig = plt.figure(figsize=size, layout="constrained")
            fig.patch.set_alpha(0)
            draw(fig)
            fig.savefig(
                OUT / f"{out}-{t}.png",
                dpi=200,
                transparent=True,
                bbox_inches="tight",
                pad_inches=0.05,
                metadata={"Software": None},
            )
            plt.close(fig)
    print("saved", out, flush=True)


def letter(ax, s, x=-0.02, y=1.08):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=FS_LETTER, fontweight="bold", ha="right")


def dot(c, l, ms=7):
    return Line2D([], [], marker="o", ls="", ms=ms, mfc=c, mec="none", label=l)


def umap_axes(ax, length=0.16, o=-0.035):
    [s.set_visible(False) for s in ax.spines.values()]
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_box_aspect(1)
    kw = dict(
        xycoords="axes fraction",
        textcoords="axes fraction",
        annotation_clip=False,
        arrowprops=dict(arrowstyle="-|>", lw=1, color=INK, shrinkA=0, shrinkB=0, mutation_scale=9),
    )
    ax.annotate("", xy=(o + length, o), xytext=(o, o), **kw)
    ax.annotate("", xy=(o, o + length), xytext=(o, o), **kw)
    ax.text(o, o - 0.02, "UMAP 1", transform=ax.transAxes, va="top", fontsize=FS_SMALL)
    ax.text(o - 0.02, o, "UMAP 2", transform=ax.transAxes, ha="right", va="bottom", rotation=90, fontsize=FS_SMALL)


def cat(ax, xy, lab, colors, s):  # random draw order, so no group hides another
    i = np.random.default_rng(0).permutation(len(lab))
    ax.scatter(*xy[i].T, s=s, c=[colors[v] for v in np.asarray(lab)[i]], lw=0)


def hier_axes(ax, xlab=True, ylab=True):
    ax.axvline(0, color=GREY, lw=0.6, zorder=0)
    ax.set_box_aspect(1)
    ax.set_xlabel(LIN if xlab else "")
    ax.set_ylabel(STEM if ylab else "")
    ax.text(0.02, 0.02, "AC-/MES-like", transform=ax.transAxes, color=AC, fontsize=FS_SMALL)
    ax.text(0.98, 0.02, "OC-like", transform=ax.transAxes, ha="right", color=OC, fontsize=FS_SMALL)


# ---------------------------------------------------------------- saved results
h = pd.read_csv(RESULTS / "hierarchy_coordinates.csv", index_col=0)
XY = h[["lineage", "stemness"]].values
state = h.state.values
cyc = np.isin(state, ["G2M", "S"])
Z = {m: dict(np.load(RES / "methods" / f"{m}.npz", allow_pickle=True)) for m in MS}
assert all((z["cells"].astype(str) == h.index.values).all() for z in Z.values())
U = {m: Z[m]["umap_harmony"] for m in MS}
H = pd.read_csv(RES / "hvg_lists.csv", index_col=0)
lab = pd.read_csv(RES / "clusters/leiden_clusters.csv", index_col=0).loc[h.index]
res = pd.read_csv(RES / "clusters/chosen_resolution.csv", index_col=0)
L2 = (lab.qsct_qsct == "L2").values
a = ad.read_h5ad(RES / "cells.h5ad")
genes = pd.Index(a.var_names)
assert (genes == H.index).all() and list(a.obs_names) == list(h.index)


def moments(M):  # cells x genes -> mean and (population) variance per gene
    M = M.astype(float)
    mu = np.asarray(M.mean(0)).ravel()
    return mu, np.asarray(M.multiply(M).mean(0)).ravel() - mu**2


QU = sp.csr_matrix(read_qumi(RES))
READS = moments(a.X)
QUMI = moments(QU)


def names(m):
    return sorted(lab[m].unique(), key=lambda c: int(c[1:]))


def ccol(m):
    n = names(m)
    return {c: CLUSTER[i] for c, i in zip(n, np.round(np.linspace(0, 8, len(n))).astype(int))}


# ---------------------------------------------------------------- figures
def cutoffs(ax, lo=-4, hi=-1):
    """Dashed lines at the approximate stemness range of the intermediate cells."""
    [ax.axhline(y, color=INK, lw=0.9, ls=(0, (5, 4)), zorder=0) for y in (lo, hi)]
    ax.text(
        0.985,
        hi - 0.15,
        "intermediate\nstemness score",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="top",
        fontsize=FS_SMALL,
        linespacing=1.1,
    )


def hierarchy(fig):
    a, b = fig.subplots(1, 2)
    cat(a, XY[~cyc], state[~cyc], STATE, 9)
    ks = [k for k in STATE if k in set(state[~cyc])]
    a.legend(handles=[dot(STATE[k], k) for k in ks], loc="upper left", handletextpad=0.2, labelspacing=0.3)
    a.set_title("Cell states, non-cycling", loc="left")
    b.scatter(*XY[~cyc].T, s=6, c=GREY, lw=0, alpha=0.5)
    b.scatter(*XY[cyc].T, s=9, c=RED, lw=0)
    b.legend(handles=[dot(GREY, "non-cycling"), dot(RED, "cycling (G2M or S)")], loc="upper left", handletextpad=0.2)
    b.set_title("Cycling cells", loc="left")
    for ax, s in zip((a, b), "ab"):
        hier_axes(ax)
        cutoffs(ax)
        letter(ax, s)


def hvg_overlap(fig):
    B = H[MS].astype(bool)
    B = B[B.any(axis=1)]
    I = B.value_counts().reset_index(name="n")
    I["deg"] = I[MS].sum(axis=1)
    x = np.arange(len(I))
    on = I[MS].values.astype(bool)
    f1, f2 = fig.subfigures(1, 2, width_ratios=[1.45, 1])
    for f in (f1, f2):
        f.patch.set_alpha(0)
    a, b = f1.subplots(2, 1, sharex=True, height_ratios=[2.2, 1])
    a.bar(
        x,
        I.n,
        width=0.7,
        color=[COL[MS[on[i].argmax()]] if I.deg[i] == 1 else RED if I.deg[i] == 4 else "#8A9297" for i in x],
    )
    for i, v in enumerate(I.n):
        a.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    a.set_ylabel("genes")
    a.tick_params(axis="x", length=0, labelbottom=False)
    a.margins(y=0.1)
    a.set_title(f"HVG overlap ({len(B):,} genes)", loc="left")
    a.legend(
        handles=[
            Line2D([], [], marker="s", ls="", ms=8, color=c, label=l)
            for c, l in ((RED, "all four"), ("#8A9297", "two or three"), (BLUE, "one only (method color)"))
        ],
        loc="upper right",
    )
    for j, m in enumerate(MS):
        b.scatter(x[~on[:, j]], np.full((~on[:, j]).sum(), j), s=45, c=FADE, lw=0)
        b.scatter(x[on[:, j]], np.full(on[:, j].sum(), j), s=45, color=COL[m], lw=0, zorder=3)
    for i in x:
        w = np.where(on[i])[0]
        b.plot([i, i], [w.min(), w.max()], color=INK, lw=1.2, zorder=2)
    b.set_ylim(3.6, -0.6)
    b.set_yticks(range(4), [NAME[m] for m in MS])
    b.tick_params(length=0, labelbottom=False)
    [s.set_visible(False) for s in b.spines.values()]
    c = f2.subplots()
    mu = READS[0]
    bins = np.arange(-3, 5.01, 0.25)
    for m in MS:
        v = np.log10(mu[H[m].values.astype(bool)])
        ls = "--" if m == "qsct_qsct" else "-"
        c.hist(v, bins=bins, histtype="stepfilled", color=COL[m], alpha=0.15, lw=0)
        c.hist(v, bins=bins, histtype="step", color=COL[m], lw=1.8, ls=ls)
        c.plot([], [], color=COL[m], lw=1.8, ls=ls, label=f"{NAME[m]} ({10 ** np.median(v):.1f})")
    c.legend(title="Method (median)", loc="upper right", alignment="left", title_fontsize=FS_SMALL)
    t = np.arange(-2, 5, 2)
    c.set_xticks(t, [f"{10. ** k:g}" for k in t])
    c.set_ylim(0, 640)
    c.set_xlabel("mean reads per cell")
    c.set_ylabel("HVGs")
    c.set_title("Mean expression of the HVGs", loc="left")
    letter(a, "a", y=1.04)
    letter(c, "b", y=1.03)


def place(ax, gs, x, y, color, fs=9, gap=(12, 12), also=()):
    """Name genes along two straight rails, parallel to the trend, just outside the named points (and the genes in
    also). Names lie outside the rails and are one line apart, so none overlap or cover a leader; points go to slots
    by the smallest total leader length, so no two leaders cross (checked)."""
    fig = ax.figure
    fig.canvas.draw()
    rd = fig.canvas.get_renderer()
    u = fig.dpi / 72
    A = ax.get_window_extent(rd)
    inv = ax.transData.inverted()
    lh = 1.2 * fs * u
    px = lambda q: np.array([ax.transData.transform((x[g], y[g])) for g in q])
    P, Q = px(gs), px([*gs, *also])
    T = [
        ax.text(
            0,
            0,
            g,
            fontsize=fs,
            fontstyle="italic",
            color=color(g),
            va="center",
            zorder=6,
            path_effects=[withStroke(linewidth=2.5, foreground=PAGE)],
        )
        for g in gs
    ]
    w = np.array([t.get_window_extent(rd).width for t in T])
    k = Q[:, 0].std() / Q[:, 1].std()
    o = Q[:, 0] - k * Q[:, 1]
    Y = np.arange(A.y0 + lh, A.y1 - lh / 2, lh)  # rail: x = k y + offset
    S = np.array([(k * v + (o.min() - gap[0] * u if d < 0 else o.max() + gap[1] * u), v, d) for v in Y for d in (-1, 1)])
    D = np.hypot(P[:, None, 0] - S[None, :, 0], P[:, None, 1] - S[None, :, 1])
    end = S[None, :, 0] + S[None, :, 2] * w[:, None]
    bad = (np.minimum(end, S[None, :, 0]) < A.x0 + 2 * u) | (end > A.x1 + 25 * u)
    leg = ax.get_legend()
    if leg:
        L = leg.get_window_extent(rd)
        bad |= (
            (np.maximum(S[None, :, 0], end) > L.x0) & (np.minimum(S[None, :, 0], end) < L.x1) & (S[None, :, 1] > L.y0 - lh / 2)
        )
    a, b = linear_sum_assignment(D + 1e5 * bad)
    assert not bad[a, b].any(), "no room"
    E = S[b, :2]
    sd = lambda o, p, q: (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    assert not any(
        sd(P[i], E[i], P[j]) * sd(P[i], E[i], E[j]) < 0 and sd(P[j], E[j], P[i]) * sd(P[j], E[j], E[i]) < 0
        for i in range(len(P))
        for j in range(i)
    ), "leaders cross"
    for i, d in enumerate(S[b, 2]):
        T[i].set_ha("left" if d > 0 else "right")
        T[i].set_position(inv.transform((E[i, 0] + 2 * u * d, E[i, 1])))
        v = inv.transform(np.array([P[i], E[i]]))
        ax.plot(v[:, 0], v[:, 1], color=color(gs[i]), lw=0.6, zorder=4, scalex=False, scaley=False)


def nudge(ax, gs, x, y, color, cloud, fs=9):
    """Name genes right next to their points: each name takes the nearest free spot around its point (18 directions,
    5 to 70 pt away). Names never overlap each other, a named point or another name's line, lines never cross, and
    spots that cover fewer points of the cloud are preferred. Each name is re-placed in turn until nothing improves.
    """
    fig = ax.figure
    fig.canvas.draw()
    rd = fig.canvas.get_renderer()
    u = fig.dpi / 72
    A = ax.get_window_extent(rd)
    px = lambda a, b: ax.transData.transform(np.c_[a, b])
    P = px([x[g] for g in gs], [y[g] for g in gs])
    C = px(*cloud)
    T = [
        ax.text(
            0,
            0,
            g,
            fontsize=fs,
            fontstyle="italic",
            color=color(g),
            ha="center",
            va="center",
            zorder=7,
            path_effects=[withStroke(linewidth=2.5, foreground=PAGE)],
        )
        for g in gs
    ]
    ext = [t.get_window_extent(rd) for t in T]
    n = len(gs)
    sd = lambda o, p, q: (p[0] - o[0]) * (q[1] - o[1]) - (p[1] - o[1]) * (q[0] - o[0])
    cross = lambda a, b, c, d: sd(a, b, c) * sd(a, b, d) < 0 and sd(c, d, a) * sd(c, d, b) < 0
    inside = lambda b, q, m=0: (q[:, 0] > b[0] - m) & (q[:, 0] < b[2] + m) & (q[:, 1] > b[1] - m) & (q[:, 1] < b[3] + m)
    line = lambda a, b: a + np.linspace(0, 1, 25)[:, None] * (b - a)
    O = []
    for i in range(n):  # candidates: box, end of the line, own cost
        w, h_ = ext[i].width / 2 + u, ext[i].height / 2
        c = []
        for R in np.arange(5, 71, 5) * u:
            for th in np.linspace(0, 2 * np.pi, 18, endpoint=False):
                v = np.array([np.cos(th), np.sin(th)])
                m = P[i] + v * R + v * [w, h_]
                b = (m[0] - w, m[1] - h_, m[0] + w, m[1] + h_)
                e = np.clip(P[i], b[:2], b[2:])
                if b[0] > A.x0 + 3 * u and b[2] < A.x1 and b[1] > A.y0 and b[3] < A.y1 and not inside(b, P, 2 * u).any():
                    c.append((b, e, m, R / u + 1.5 * inside(b, C).sum()))
        O.append(c)

    def clash(i, a, j, b):
        return (
            (a[0][0] < b[0][2] + 2 * u and b[0][0] < a[0][2] + 2 * u and a[0][1] < b[0][3] and b[0][1] < a[0][3])
            or cross(P[i], a[1], P[j], b[1])
            or inside(a[0], line(P[j], b[1])).any()
            or inside(b[0], line(P[i], a[1])).any()
        )

    at = [None] * n
    for _ in range(12):
        old = list(at)
        for i in np.argsort(-P[:, 1]):
            at[i] = min(O[i], key=lambda a: a[3] + 1e4 * sum(clash(i, a, j, at[j]) for j in range(n) if j != i and at[j]))
        if old == at:
            break
    assert not any(clash(i, at[i], j, at[j]) for i in range(n) for j in range(i)), "names overlap"
    inv = ax.transData.inverted()
    for i, (b, e, m, _) in enumerate(at):
        T[i].set_position(inv.transform(m))
        v = inv.transform(np.array([P[i], e]))
        ax.plot(v[:, 0], v[:, 1], color=color(gs[i]), lw=0.7, zorder=6, scalex=False, scaley=False)


# Known cell-type / state markers that are HVGs of each method, over the whole expression range
MARK = {
    "libsize_dispersion": "SLC14A1 TBR1 KLK6 LGR6 CHI3L1 ADM EMP1 CALB1 MOG HOPX CD44 STMN2 MKI67 TOP2A GPR17 MLC1 MBP SLC1A3 AQP4 VIM PLP1 GFAP PDGFRA",
    "libsize_vst": "CA9 WIF1 FOXM1 HJURP KIFC1 NREP GJB1 ADM ANXA1 ANXA2 EMP1 MOG CNR1 HOPX RND3 CD44 STMN2 MKI67 TOP2A GPR17 MBP SLC1A3 SOX4 AQP4 VIM PLP1 GFAP PDGFRA",
    "sct_sct": "WIF1 NINJ2 CDC25C ADM ANXA1 CNR1 HOPX RND3 CD44 STMN2 MKI67 TOP2A GPR17 PLLP MLC1 MBP SLC1A3 AQP4 VIM PLP1 GFAP PDGFRA",
    "qsct_qsct": "SST TAC1 NINJ2 ANXA1 ANXA2 EMP1 NREP DDIT3 MOG HOPX RND3 CD44 STMN2 HES6 MKI67 TOP2A GPR17 OMG MBP S100B LDHA OLIG1 AQP4 VIM PLP1 GFAP PDGFRA",
}
TOP = ["FOS", "TUBA1A"]  # high-variance genes, named where they are HVGs


def mean_variance(fig):
    axs = fig.subplots(2, 2, sharex=True).ravel()
    fig.get_layout_engine().set(hspace=0.06)
    todo = []
    for ax, m, s in zip(axs, MS, "abcd"):
        mu, v = QUMI if m == "qsct_qsct" else READS
        on = H[m].values.astype(bool)
        ok = (mu > 0) & (v > 0)
        ax.scatter(mu[ok & ~on], v[ok & ~on], s=2.5, c=GREY, lw=0, alpha=0.5)
        ax.scatter(mu[ok & on], v[ok & on], s=3, c=RED, lw=0, alpha=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("mean quasi-UMIs per cell" if m == "qsct_qsct" else "mean reads per cell")
        ax.set_ylabel("variance")
        ax.set_title(NAME[m], loc="left")
        letter(ax, s, y=1.03)
        if s == "a":
            ax.legend(handles=[dot(RED, "HVG (2,000)"), dot(GREY, "not selected")], loc="upper left", handletextpad=0.2)
        gs = MARK[m].split()
        assert H[m].reindex(gs).eq(True).all(), m
        gs += [g for g in TOP if H[m][g]]
        ax.tick_params(labelbottom=True)
        todo.append((ax, gs, pd.Series(mu, genes), pd.Series(v, genes), (mu[ok], v[ok]), H[m].astype(bool)))
    fig.canvas.draw()
    fig.set_layout_engine("none")
    axs[0].set_xlim(5e-4, 1e5)
    for ax, gs, x, y, cl, on in todo:
        ax.scatter(x[gs], y[gs], s=14, c=[RED if on[g] else GREY for g in gs], ec=INK, lw=0.5, zorder=5)
        place(ax, gs, x, y, lambda g: RED if on[g] else INK, gap=(16, 58))


def scree(fig):
    V = pd.read_csv(RES / "variance_per_pc.csv", header=[0, 1], index_col=0)
    axs = fig.subplots(1, 4)
    for ax, (st, cum), s in zip(
        axs, (("before Harmony", 0), ("before Harmony", 1), ("after Harmony", 0), ("after Harmony", 1)), "abcd"
    ):
        for m in MS:
            v = V[NAME[m], st].dropna()
            ax.plot(
                v.index,
                v.cumsum() if cum else v,
                "o--" if m == "qsct_qsct" else "o-",
                ms=2.5,
                lw=1.2,
                color=COL[m],
                label=NAME[m],
            )
        ax.axvline(30, color=GREY, lw=0.8, ls=":")
        ax.set_xlim(0, 51)
        ax.set_xlabel("number of PCs" if cum else "PC")
        ax.set_ylabel(("cumulative " if cum else "") + "% of total variance")
        ax.set_ylim(0, 23.5 if cum else 5.1)
        ax.set_title(st[0].upper() + st[1:], loc="left")
        letter(ax, s)
    axs[0].legend(loc="upper right")


def loadings(fig, pc, n=10):
    T = pd.read_csv(RES / f"pc{pc}_loadings.csv", index_col=0)
    axs = fig.subplots(1, 4)
    for ax, m, s in zip(axs, MS, "abcd"):
        o = T[m].dropna().sort_values()
        v = pd.concat([o.iloc[:n], o.iloc[-n:]])
        y = np.r_[np.arange(n), np.arange(n) + n + 0.6]
        ax.barh(y, v, height=0.8, color=[COL[m] if q > 0 else GREY for q in v])
        ax.set_yticks(y, v.index, fontstyle="italic", fontsize=9)
        ax.axvline(0, color=INK, lw=0.6)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel(f"loading, PC{pc}")
        ax.set_title(f"{NAME[m]} (PC{pc})", loc="left")
        letter(ax, s, y=1.03)


def pc1_loadings(fig):
    loadings(fig, 1)


def pc2_loadings(fig):
    loadings(fig, 2)


def pc_umap(fig, pc):
    axs = fig.subplots(1, 4)
    for ax, m, s in zip(axs, MS, "abcd"):
        v = Z[m]["harmony"][:, pc - 1]
        v = v - v.mean()
        k = np.abs(np.percentile(v, [1, 99])).max()
        i = np.random.default_rng(0).permutation(len(v))
        n = Normalize(-k, k)
        ax.scatter(*U[m][i].T, s=5, c=v[i], cmap="RdBu_r", norm=n, lw=0)
        umap_axes(ax)
        ax.set_title(f"{NAME[m]} (PC{pc})", loc="left")
        letter(ax, s)
        cb = fig.colorbar(ScalarMappable(n, "RdBu_r"), ax=ax, orientation="horizontal", shrink=0.6, pad=0.06, aspect=18)
        cb.set_label(f"PC{pc} score")
        cb.outline.set_visible(False)


def pc1_umap(fig):
    pc_umap(fig, 1)


def pc2_umap(fig):
    pc_umap(fig, 2)


def umaps(fig):
    for f, (v, colors), s in zip(fig.subfigures(2, 1), ((h.tumor.values, TUMOR), (state, STATE)), "ab"):
        f.patch.set_alpha(0)
        axs = f.subplots(1, 4)
        ks = [k for k in colors if k in set(v)]
        for ax, m in zip(axs, MS):
            cat(ax, U[m], v, colors, 5)
            umap_axes(ax)
            ax.set_title(NAME[m] if s == "a" else "", loc="left")
        f.legend(
            handles=[dot(colors[k], k) for k in ks],
            loc="outside lower center",
            ncol=len(ks),
            handletextpad=0.1,
            columnspacing=1.2,
        )
        letter(axs[0], s)


def leiden_sweep(fig):
    sw = pd.read_csv(RES / "clusters/sweep.csv")
    axs = fig.subplots(2, 4, sharex=True, sharey="row")
    for j, m in enumerate(MS):
        d = sw[sw.method == m]
        p, q = axs[:, j]
        c = COL[m]
        p.fill_between(d.resolution, d.stability_q25, d.stability_q75, color=c, alpha=0.25, lw=0)
        p.plot(d.resolution, d.stability, "-o", ms=2.5, lw=1, color=c)
        p.axhline(0.9, color=GREY, lw=0.8, ls="--")
        q.plot(d.resolution, d.vrc, "-o", ms=2.5, lw=1, color=c)
        [x.axvline(res.resolution[m], color=RED, lw=1, zorder=0) for x in (p, q)]
        p.set_title(f"{NAME[m]}: {res.resolution[m]:g}, k = {int(res.k[m])}", loc="left")
        q.set_xlabel("Leiden resolution (γ)")
        t = q.twinx()
        t.step(d.resolution, d.k, where="mid", color=INK, lw=0.9, ls=":")
        t.set_ylim(0, 40)
        last = j == 3
        t.spines["right"].set_visible(last)
        t.set_yticks([0, 20, 40] if last else [])
        if last:
            t.set_ylabel("clusters (dotted)")
    axs[0, 0].set_ylabel("stability (ARI)")
    axs[0, 0].set_ylim(0.5, 1.01)
    axs[1, 0].set_ylabel("VRC")
    axs[1, 0].set_ylim(0, None)
    axs[0, 0].yaxis.set_label_coords(-0.3, 0.5)
    axs[1, 0].yaxis.set_label_coords(-0.3, 0.5)
    letter(axs[0, 0], "a", -0.12)
    letter(axs[1, 0], "b", -0.12)


def leiden_umap(fig):
    """(a) The chosen Leiden clusters and (b) the Liu et al. 2022 cell states on the UMAP of each method."""
    for f, t, s in zip(
        fig.subfigures(2, 1, height_ratios=[1, 1.1]),
        ("Unsupervised Leiden clustering", "Liu et al. 2022 reference"),
        "ab",
    ):
        f.patch.set_alpha(0)
        f.suptitle(t, x=0.03, ha="left", fontsize=FS_TITLE + 1, fontweight="bold")
        f.text(0.005, 0.985, s, fontsize=FS_LETTER, fontweight="bold", va="top")
        for ax, m in zip(f.subplots(1, 4), MS):
            cat(ax, U[m], lab[m].values if s == "a" else state, ccol(m) if s == "a" else STATE, 5)
            umap_axes(ax)
            ax.set_title(NAME[m], loc="left")
            for c in names(m) if s == "a" else ():
                w = (lab[m] == c).values
                ax.annotate(
                    c,
                    np.median(U[m][w], axis=0),
                    xytext=(0, 9 if w.sum() < 60 else 0),
                    textcoords="offset points",
                    fontsize=9,
                    fontweight="bold",
                    color="black",
                    ha="center",
                    va="center",
                    bbox=dict(boxstyle="round,pad=.12", fc="white", ec="none", alpha=0.75),
                )
        if s == "b":
            ks = [k for k in STATE if k in set(state)]
            f.legend(
                handles=[dot(STATE[k], k) for k in ks],
                loc="outside lower center",
                ncol=len(ks),
                handletextpad=0.1,
                columnspacing=1.2,
            )


def ring(ax, P, q=0.9, **kw):
    """Dashed ellipse around the central share q of the points (Mahalanobis distance); returns its center and
    outline."""
    c, C = np.median(P, axis=0), np.cov(P.T)
    w, V = np.linalg.eigh(C)
    d = np.quantile(np.sqrt(np.einsum("ij,jk,ik->i", P - c, np.linalg.inv(C), P - c)), q)
    t = np.linspace(0, 2 * np.pi, 200)
    E = c + (np.c_[np.cos(t), np.sin(t)] * d * np.sqrt(w)) @ V.T
    ax.plot(*E.T, color=INK, lw=1.3, ls=(0, (4, 2.5)), zorder=6, scalex=False, scaley=False)
    return c, E


def leiden_hierarchy(fig):
    """(a) Liu et al. 2022 states, (b) SCT qUMI clusters, (c) its cluster L2 alone, (d-f) clusters of the other
    methods; the ellipse around L2 is the same in b-f."""
    axs = fig.subplots(2, 3)
    E = {}
    for i, (ax, s, m) in enumerate(zip(axs.flat, "abcdef", ("ref", MS[3], "L2", *MS[:3]))):
        if m == "ref":
            c = STATE
            cat(ax, XY, state, c, 5)
            ks, t = [k for k in STATE if k in set(state)], "Liu et al. 2022 reference"
        elif m == "L2":
            c = {"L2": CLUSTER[1]}
            ax.scatter(*XY[~L2].T, s=5, c=FADE, lw=0)
            ax.scatter(*XY[L2].T, s=10, c=c["L2"], lw=0)
            ks, t = ["L2"], f"SCT qUMI, L2 (n = {L2.sum()})"
        else:
            c = ccol(m)
            cat(ax, XY, lab[m].values, c, 5)
            ks, t = names(m), NAME[m]
        ax.legend(
            handles=[dot(c[k], k, 5) for k in ks],
            loc="upper left",
            bbox_to_anchor=(-0.02, 1.02),
            fontsize=8,
            handletextpad=0.1,
            labelspacing=0.2,
        )
        hier_axes(ax, i > 2, i % 3 == 0)
        ax.set_title(t, loc="left")
        letter(ax, s)
        if i:
            E[i] = ring(ax, XY[L2])[1]
    k = 1.0
    p, q = [
        min((e for e in E[i] if abs(e[1] + k) < 0.15), key=lambda e: g * e[0]) for i, g in ((1, -1), (2, 1))
    ]  # right edge in b, left edge in c
    fig.add_artist(
        ConnectionPatch(
            p,
            q,
            "data",
            "data",
            axesA=axs[0, 1],
            axesB=axs[0, 2],
            arrowstyle="-|>",
            mutation_scale=11,
            color=INK,
            lw=1.2,
            shrinkA=0,
            shrinkB=0,
            zorder=10,
        )
    )


EXCLUDED = set(pd.read_csv(RES / "excluded_genes.csv", index_col=0).index)  # may not become HVGs: left out here too


def up_in_l2(name):
    """Pseudobulk DESeq2 table and the genes up in L2: adjusted p < 0.05, shrunken log2 fold change > 1, detected in
    >= 25% of L2 cells, same direction on single cells."""
    d = RES / f"l2_vs_{name}"
    T = pd.read_csv(d / "pseudobulk.csv", index_col=0)
    c = pd.read_csv(d / "cells_de.csv", index_col=0).reindex(T.index)
    k = ~T.index.isin(EXCLUDED)
    T, c = T[k], c[k]
    return T, list(T.index[(T.padj < 0.05) & (T.log2FC > 1) & (c.pct_test >= 0.25) & (c.log2FC > 0)])


DE = {k: up_in_l2(k) for k in ("rest", "opc", "ac")}
UP = DE["rest"][1]
HB = H[MS].astype(bool)
GRP = ["HVG, SCT qUMI only", "HVG across methods", "not an HVG"]


def grp(g):
    return GRP[1] if HB.loc[g, MS[:3]].any() else GRP[0] if HB.loc[g, "qsct_qsct"] else GRP[2]


def gcol(g):
    return dict(zip(GRP, (RED, "#F5A623", "#8A9297")))[grp(g)]


def gtxt(g):
    return dict(zip(GRP, (RED, "#F5A623" if INK == "white" else "#C77F00", "#B5BBBE" if INK == "white" else "#6B7276")))[grp(g)]


def gleg(gs):
    return [
        dot(
            gcol(next(g for g in H.index if grp(g) == q)),
            q + ("" if gs is None else f" ({sum(grp(g) == q for g in gs)})"),
        )
        for q in GRP
    ]


def l2_cells(fig):
    axs = fig.subplots(1, 4)
    for ax, m, s in zip(axs, MS, "abcd"):
        ax.scatter(*U[m][~L2].T, s=4, c=FADE, lw=0)
        ax.scatter(*U[m][L2].T, s=9, c=RED, lw=0)
        umap_axes(ax)
        ax.set_title(NAME[m], loc="left")
        letter(ax, s)
    fig.legend(handles=[dot(RED, "L2 cells (SCT qUMI embedding)")], loc="outside lower center", handletextpad=0.1)


S5 = pd.read_csv(DATA / "filbin2018_tableS5_programs.tsv", sep="\t")
LINEAGE = set(S5[["AC", "OPC-shared", "OPC-variable"]].stack())  # Filbin 2018 AC and OPC program genes
TEXT = ["VIM", "TMSB4X", "TAGLN2", "LGALS3", "TNC", "EMP1", "ITGA7", "DLL1", "DLL3", "NREP"]  # always named if up in L2


def l2_volcano(fig, n=13):
    """L2 against all other cells, the OPC-like clusters (L4, L6) and the AC-like cluster (L1); square-root y-axis;
    named: the n genes up in L2 with the lowest adjusted p, and every one in TEXT or LINEAGE."""
    axs = fig.subplots(1, 3)
    todo = []
    top = 1.08 * max(-np.log10(T.padj.min()) for T, _ in DE.values())
    for ax, (k, (T, up)), t, xl, s in zip(
        axs,
        DE.items(),
        ("L2 vs all other cells", "L2 vs OPC-like (L4, L6)", "L2 vs AC-like (L1)"),
        ("all other cells", "L4 and L6", "L1"),
        "abc",
    ):
        x, y = T.log2FC, -np.log10(T.padj)
        o = T.index.difference(up)
        ax.scatter(x[o], y[o], s=5, c=FADE, lw=0)
        ax.scatter(x[up], y[up], s=20, c=[gcol(g) for g in up], ec=INK, lw=0.4, zorder=5)
        ax.set_yscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), np.square))
        ax.set_ylim(0, top)
        ax.set_yticks([0, 1, 2, 5, 10, 20, 40])
        ax.set_xlim(-12, 16.5)
        ax.set_xticks(range(-10, 11, 5))
        [ax.axvline(q, color=GREY, lw=0.7, ls="--", zorder=0) for q in (-1, 1)]
        ax.axhline(-np.log10(0.05), color=GREY, lw=0.7, ls="--", zorder=0)
        ax.set_xlabel(f"log2 fold change, L2 vs {xl}")
        ax.set_ylabel("−log10 adjusted p" if s == "a" else "")
        ax.set_title(f"{t}: {len(up)} up", loc="left")
        letter(ax, s, y=1.04)
        gs = list(T.loc[up].sort_values("padj").index)
        todo.append((ax, list(dict.fromkeys(gs[:n] + [g for g in gs if g in TEXT or g in LINEAGE])), x, y))
    fig.legend(handles=gleg(None) + [dot(FADE, "other genes")], loc="outside lower center", ncol=4, handletextpad=0.2)
    fig.canvas.draw()
    for ax, gs, x, y in todo:
        X, Y = 8.2, np.linspace(0.4, 0.96 * top**0.5, len(gs)) ** 2
        A = ax.transData.transform(np.c_[x[gs], y[gs]])
        B = ax.transData.transform(np.c_[np.full(len(gs), X), Y])
        for i, j in zip(*linear_sum_assignment(np.hypot(*(A[:, None] - B[None]).transpose(2, 0, 1)))):
            g = gs[i]
            ax.plot([x[g], X], [y[g], Y[j]], color=gcol(g), lw=0.5, alpha=0.8, zorder=4)
            ax.text(X + 0.15, Y[j], g, color=gtxt(g), ha="left", va="center", fontstyle="italic", fontsize=12)


def l2_genes(fig):
    """Left: genes up in L2 on the quasi-UMI mean-variance plot. Right: expression of four of them on the SCT qUMI UMAP."""
    left, right = fig.subfigures(1, 2, width_ratios=[1.62, 1], wspace=0.04)
    for f in (left, right):
        f.patch.set_alpha(0)
    l2_expression(right)
    a = left.subplots()
    mu, v = [pd.Series(q, genes) for q in QUMI]
    ok = (mu > 0) & (v > 0)
    g = UP
    a.scatter(mu[ok], v[ok], s=3, c=FADE, lw=0)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(mu[g].min() / 3, mu[g].max() * 3)
    a.set_ylim(v[g].min() / 3, v[g].max() * 2)
    a.scatter(mu[g], v[g], s=22, c=[gcol(q) for q in g], ec=INK, lw=0.5, zorder=5)
    a.set_xlabel("mean quasi-UMIs per cell")
    a.set_ylabel("variance")
    a.set_title("Genes up in L2 vs all other cells", loc="left")
    a.legend(handles=gleg(g), loc="upper left", handletextpad=0.2)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    by = list(DE["rest"][0].loc[g].sort_values("padj").index)
    show = [q for q in by if grp(q) != GRP[2]] + [q for q in by if grp(q) == GRP[2]][:10]
    place(a, show, mu, v, gtxt, fs=10, also=UP)


def l2_markers(fig):
    """Classic AC and OPC markers in the AC-like cluster, L2 and the OPC-like clusters: mean log1p quasi-UMIs
    (scaled to the median depth) as color and number, share of cells detecting as size."""
    A, O = "GFAP AQP4 APOE CLU SLC1A3".split(), "OLIG1 OLIG2 PDGFRA CSPG4 SOX10".split()
    gs = A + O
    ax = fig.subplots()
    M = QU.astype(float)
    d = np.asarray(M.sum(1)).ravel()
    X = M[:, genes.get_indexer(gs)].toarray()
    N = np.log1p(X / d[:, None] * np.median(d))
    rows = {"AC-like (L1)": ["L1"], "L2": ["L2"], "OPC-like (L4, L6)": ["L4", "L6"]}
    K = [lab.qsct_qsct.isin(c).values for c in rows.values()]
    mean, pct = np.array([N[k].mean(0) for k in K]), np.array([(X[k] > 0).mean(0) for k in K])
    assert ((mean[1] - mean[0]) * (mean[2] - mean[1]) > 0).all(), "L2 not between"
    x = np.arange(10) + 0.5 * (np.arange(10) > 4)
    xx, yy = np.meshgrid(x, [0, 1, 2])
    size = lambda f: 330 * f
    q = ax.scatter(xx, yy, s=size(pct), c=mean, cmap="viridis", vmin=0, lw=0)
    [ax.text(i, j + 0.43, f"{v:.1f}", ha="center", va="center", fontsize=9) for i, j, v in zip(xx.flat, yy.flat, mean.flat)]
    ax.set_xticks(x, gs, fontstyle="italic", rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks([0, 1, 2], [f"{r}, n = {k.sum():,}" for r, k in zip(rows, K)])
    ax.set_ylim(2.65, -0.5)
    ax.set_xlim(-0.6, 10.1)
    ax.tick_params(length=0)
    [s.set_visible(False) for s in ax.spines.values()]
    [
        ax.text(x[i : i + 5].mean(), -0.62, s, ha="center", va="bottom", fontsize=FS_TITLE)
        for i, s in ((0, "AC markers"), (5, "OPC markers"))
    ]
    cb = fig.colorbar(q, ax=ax, shrink=0.75, aspect=12, pad=0.02)
    cb.set_label("mean log expression")
    cb.outline.set_visible(False)
    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", ms=size(f) ** 0.5, mfc=GREY, mec="none", label=f"{f:.0%}") for f in (0.25, 0.5, 1)
        ],
        title="cells detecting",
        title_fontsize=FS_SMALL,
        loc="outside right center",
        labelspacing=1.1,
    )


def l2_expression(fig):
    sg = (RES / "qsct/sct_genes.txt").read_text().split("\n")
    R = np.memmap(RES / "qsct/sct_residuals.f32", dtype=np.float32, mode="r").reshape(len(h), -1)
    assert (RES / "qsct/cells.txt").read_text().split() == list(h.index)
    for ax, g, s in zip(fig.subplots(2, 2).flat, ("VIM", "TMSB4X", "TAGLN2", "NREP"), "abcd"):
        z = np.asarray(R[:, sg.index(g)], float)
        z = (z - z.mean()) / z.std()
        i = np.argsort(z)
        lo, hi = np.percentile(z, [1, 99])
        q = ax.scatter(*U["qsct_qsct"][i].T, s=5, c=z[i], cmap="viridis", vmin=lo, vmax=hi, lw=0)
        umap_axes(ax)
        ax.set_title(g, loc="left", fontstyle="italic")
        letter(ax, s)
        cb = fig.colorbar(q, ax=ax, orientation="horizontal", shrink=0.6, pad=0.06, aspect=18)
        cb.set_label("z-scored expression")
        cb.outline.set_visible(False)


# ---------------------------------------------------------------- noise and number of HVGs
# Version: label, results, line color in the light theme and in the dark theme (None: INK)
VERS = {
    "baseline": ("Baseline (2,000 HVGs)", RES, None, None),
    "neighbors": ("Neighbor transcripts", RESULTS / "neighbors", RED, RED),
    "low_gene_dropout": ("Dropout in low genes", RESULTS / "low_gene_dropout", "#A23FB5", "#D98BEA"),
    "low_gene_bursts": ("Extra variance in low genes", RESULTS / "low_gene_bursts", "#F5A623", "#F5A623"),
    **{
        f"{n}hvg": (f"{n:,} HVGs", RESULTS / f"{n}hvg", l, d)
        for n, l, d in (
            (500, "#9CCBEB", "#3F5F96"),
            (1000, "#5B9FD6", "#4F82CF"),
            (5000, "#2C62A8", "#6FAEF5"),
            (10000, "#132F63", "#5FD9EE"),
        )
    },
}
SIMS = ["neighbors", "low_gene_dropout", "low_gene_bursts"]
NUMS = [v for v in VERS if v.endswith("hvg")]


def vread(v, f, **kw):
    return pd.read_csv(VERS[v][1] / f, **kw)


def vumap(v, m):
    z = np.load(VERS[v][1] / "methods" / f"{m}.npz", allow_pickle=True)
    assert (z["cells"].astype(str) == h.index.values).all()
    return z["umap_harmony"]


def vcol(v):
    return VERS[v][3 if INK == "white" else 2] or INK


def vhvg(v):
    L = vread(v, "hvg_lists.csv", index_col=0)
    assert (L.index == H.index).all()
    return L[MS].astype(bool)


def variants_umap(fig):
    axs = fig.subplots(len(VERS), 4)
    ks = [k for k in STATE if k in set(state)]
    for i, (v, s) in enumerate(zip(VERS, "abcdefgh")):
        for ax, m in zip(axs[i], MS):
            cat(ax, vumap(v, m), state, STATE, 5)
            umap_axes(ax)
            ax.set_title(NAME[m] if i == 0 else "", loc="left")
        axs[i, 0].text(
            -0.2,
            0.5,
            VERS[v][0],
            transform=axs[i, 0].transAxes,
            rotation=90,
            ha="center",
            va="center",
            fontsize=FS_TITLE,
        )
        letter(axs[i, 0], s, x=-0.14, y=1.0)
    fig.legend(
        handles=[dot(STATE[k], k) for k in ks],
        loc="outside lower center",
        ncol=len(ks),
        handletextpad=0.1,
        columnspacing=1.2,
    )


def new_hvgs(m):
    """HVGs of each version that are not in the baseline; for the numbers of HVGs, each larger set only adds the
    genes that no smaller one has."""
    B = {v: vhvg(v)[m].values for v in VERS}
    base = B["baseline"]
    n, seen = {w: B[w] & ~base for w in SIMS}, base.copy()
    for w in NUMS:
        n[w] = B[w] & ~seen
        seen |= B[w]
    return B, n


def new_scatter(ax, x, y, ok, B, n):
    """Mean against variance, HVGs that are not in the baseline by version. Genes new in several simulations take
    the color of the first one in VERS."""
    base = B["baseline"]
    ax.scatter(x[ok], y[ok], s=2, c=FADE, lw=0)
    ax.scatter(x[base & ok], y[base & ok], s=3, c=INK, lw=0)
    for w in [*NUMS[::-1], *SIMS[::-1]]:
        k = n[w] & ok
        ax.scatter(x[k], y[k], s=3 if w in NUMS else 6, c=vcol(w), lw=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    return [dot(INK, "baseline HVGs (2,000)")] + [
        dot(vcol(w), f"new: {VERS[w][0][0].lower() + VERS[w][0][1:]} ({n[w].sum():,})") for w in (*SIMS, *NUMS) if n[w].any()
    ]


def variants_qsct(fig, m="qsct_qsct"):
    """SCT qUMI, after Harmony: (a, b) % of the total variance of each version's own PCA input; (c) density of the
    HVGs by mean expression; (d) HVGs that are not in the baseline. c and d use each gene's mean and variance
    without simulated noise in every version, so a shift means that other genes were chosen."""
    (a, b), (c, d) = fig.subplots(2, 2)
    x = np.linspace(-4, 4.5, 500)
    B, n = new_hvgs(m)
    lr = np.log10(READS[0])
    end = {}
    for v in VERS:
        y = vread(v, "variance_per_pc.csv", header=[0, 1], index_col=0)[NAME[m], "after Harmony"].dropna()
        assert len(y) == 30
        k = dict(color=vcol(v), lw=1.7, zorder=4 if v == "baseline" else 3)
        a.plot(y.index, y, label=VERS[v][0], **k)
        b.plot(y.index, y.cumsum(), **k)
        c.plot(x, gaussian_kde(lr[B[v]])(x), **k)
        end[v] = y.sum()
    for ax, xl, yl, t in (
        (a, "PC", "% of total variance", "variance per PC"),
        (b, "number of PCs", "cumulative % of total variance", "cumulative variance"),
    ):
        ax.set_xlim(0, 30.5)
        ax.set_ylim(0, None)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{NAME[m]}: {t}", loc="left")
    b.set_ylim(0, 29)
    b.set_xlim(0, 38)
    b.set_xticks(range(0, 31, 5))
    ys = -1.0
    for v in sorted(end, key=end.get):  # totals beside the line ends, at least one text line apart
        ys = max(end[v], ys + 1.45)
        b.annotate(
            f"{end[v]:.1f}%",
            (30, end[v]),
            (32.2, ys),
            fontsize=FS_SMALL,
            va="center",
            arrowprops=dict(arrowstyle="-", lw=0.9, ls=(0, (2, 2)), color=vcol(v), shrinkA=0, shrinkB=0),
        )
    a.legend(loc="upper right")
    k = np.arange(-4, 5, 2)
    c.set_xticks(k, [f"{10. ** i:g}" for i in k])
    c.set_ylim(0, None)
    c.set_xlabel("mean reads per cell (no simulated noise)")
    c.set_ylabel("density of HVGs")
    c.set_title(f"{NAME[m]}: expression of the HVGs", loc="left")
    c.text(0.02, 0.96, "median reads per cell", transform=c.transAxes, fontsize=FS_SMALL, va="center")
    for i, v in enumerate(VERS, 1):
        h_ = 0.96 - 0.06 * i
        c.plot([0.02, 0.055], [h_, h_], transform=c.transAxes, color=vcol(v), lw=1.7)
        c.text(
            0.13,
            h_,
            f"{10 ** np.median(lr[B[v]]):.1f}",
            transform=c.transAxes,
            fontsize=FS_SMALL,
            va="center",
            ha="right",
        )
        c.text(0.145, h_, VERS[v][0].replace(" (2,000 HVGs)", ""), transform=c.transAxes, fontsize=FS_SMALL, va="center")
    mu, v = QUMI
    ok = (mu > 0) & (v > 0)
    d.legend(handles=new_scatter(d, mu, v, ok, B, n), loc="upper left", handletextpad=0.2, fontsize=9)
    d.set_ylim(None, v.max() * 100)
    d.set_xlabel("mean quasi-UMIs per cell (no simulated noise)")
    d.set_ylabel("variance (no simulated noise)")
    d.set_title(f"{NAME[m]}: newly selected HVGs", loc="left")
    for ax, q in zip((a, b, c, d), "abcd"):
        letter(ax, q, y=1.03)


def variants_residual_variance(fig, m="qsct_qsct"):
    """SCTransform residual variance of the quasi-UMIs without simulated noise (all cells), genes colored as in
    panel d of variants_qsct."""
    G = pd.read_csv(RES / "qsct/sct_gene_attr.csv", index_col=0).reindex(genes)
    x, y = G.gmean.values, G.residual_variance.values
    ok = (x > 0) & (y > 0)
    B, n = new_hvgs(m)
    ax = fig.subplots()
    L = new_scatter(ax, x, y, ok, B, n)
    ax.axhline(1, color=GREY, lw=1.2, zorder=0)
    ax.legend(handles=L, loc="upper left", bbox_to_anchor=(1, 1), handletextpad=0.2)
    ax.set_xlabel("geometric mean quasi-UMIs per cell (no simulated noise)")
    ax.set_ylabel("Pearson residual variance\n(no simulated noise)")
    ax.set_title(f"{NAME[m]}: residual variance of the newly selected HVGs", loc="left")
    top = list(pd.Series(np.where(B["baseline"], y, 0), genes).nlargest(12).index)
    who = dict.fromkeys(top)
    seen = np.zeros(len(genes), bool)
    for w in (
        *SIMS,
        *NUMS,
        # the new HVGs of each version with the highest residual variance, each named once, in the color it is drawn in
    ):
        k = n[w] & ok & ~seen
        seen |= n[w]
        who.update(dict.fromkeys(pd.Series(np.where(k, y, 0), genes)[k].nlargest(3).index, w))
    ax.set_ylim(None, 300)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    X, Y = pd.Series(x, genes), pd.Series(y, genes)
    w = list(who)
    ax.scatter(X[w], Y[w], s=16, c=[vcol(who[g]) if who[g] else INK for g in w], ec=INK, lw=0.5, zorder=5)
    nudge(ax, w, X, Y, lambda g: vcol(who[g]) if who[g] else INK, (x[ok], y[ok]))


def beside(ax, cloud, groups, fs=FS):
    """Write each group's label in its color in the free spot nearest to the dense part of the group: no point or
    other label is covered, and spots closer to another group are penalized."""
    fig = ax.figure
    rd = fig.canvas.get_renderer()
    u = fig.dpi / 72
    px = ax.transData.transform
    A = ax.get_window_extent(rd)
    C = px(cloud)
    done = []
    core = [(lambda q: q[(d := gaussian_kde(q.T)(q.T)) >= np.quantile(d, 0.5)])(px(g[0])) for g in groups]
    gap = lambda b, q: np.hypot(
        np.maximum(np.maximum(b[0] - q[:, 0], q[:, 0] - b[2]), 0),
        np.maximum(np.maximum(b[1] - q[:, 1], q[:, 1] - b[3]), 0),
    )
    for k, (_, c, s) in enumerate(groups):
        T = ax.text(0, 0, s, color=c, fontsize=fs, ha="center", va="center", zorder=7)
        e = T.get_window_extent(rd)
        w, h_ = e.width / 2, e.height / 2
        best = (np.inf, None)
        for x in np.arange(A.x0 - w, A.x1 + 1.6 * w, 2 * u):
            for y in np.arange(A.y0 + 0.18 * A.height, A.y1 + h_, 2 * u):
                b = (x - w, y - h_, x + w, y + h_)
                if gap(b, C).min() < 3 * u or any(
                    b[0] < d[2] + 3 * u and d[0] < b[2] + 3 * u and b[1] < d[3] + u and d[1] < b[3] + u for d in done
                ):
                    continue
                own = gap(b, core[k]).min()
                cost = (
                    own
                    + 0.25 * np.hypot(*(core[k].mean(0) - [x, y]))
                    + 2 * max(0, own - min(gap(b, core[o]).min() for o in range(len(core)) if o != k))
                )
                if cost < best[0]:
                    best = (cost, (x, y), b)
        T.set_position(ax.transData.inverted().transform(best[1]))
        done.append(best[2])


def variants_knn(fig, m="qsct_qsct"):
    """SCT qUMI embedding of each version, cells by baseline cluster, with the mean % of the K nearest neighbors of
    an L2 cell (30 Harmony PCs) in each group; K = 15, as in the graph for Leiden and the UMAPs."""
    q = lab[m].values
    K = 15
    G = {
        "Other L2 cells": (L2, RED),
        "OPC-like (L4, L6)": (np.isin(q, ["L4", "L6"]), "#8E7CC3"),
        "AC-like (L1)": (q == "L1", AC),
    }
    for ax, v, s in zip(fig.subplots(2, 4).flat, VERS, "abcdefgh"):
        u = vumap(v, m)
        X = np.load(VERS[v][1] / "methods" / f"{m}.npz", allow_pickle=True)["harmony"]
        i = NearestNeighbors(n_neighbors=K + 1).fit(X).kneighbors(X[L2], return_distance=False)[:, 1:]
        assert X.shape[1] == 30
        ax.scatter(*u.T, s=4, c=FADE, lw=0)
        [ax.scatter(*u[w].T, s=9 if c == RED else 4, c=c, lw=0, zorder=3 if c == RED else 2) for w, c in G.values()]
        umap_axes(ax)
        ax.set_title(VERS[v][0], loc="left")
        letter(ax, s)
        p = [100 * w[i].mean() for w, _ in G.values()]
        ax._pct = (u, [(u[w], c, f"{z:.1f}%") for (w, c), z in zip(G.values(), p)])
    fig.legend(
        handles=[dot(c, n) for n, (_, c) in G.items()] + [dot(FADE, "other clusters")],
        loc="outside lower center",
        ncol=4,
        handletextpad=0.1,
    )
    fig.canvas.draw()
    [beside(ax, *ax._pct) for ax in fig.axes]


def variants_l2(fig):
    """SCT qUMI: (a, c) each version's own Leiden clusters (numbered within it), (b, d) the 82 baseline L2 cells;
    simulations above, numbers of HVGs below."""
    axs = fig.subplots(4, 4)
    m = "qsct_qsct"
    for j, v in enumerate(VERS):
        u = vumap(v, m)
        l = vread(v, "clusters/leiden_clusters.csv", index_col=0).loc[h.index, m]
        n = sorted(l.unique(), key=lambda c: int(c[1:]))
        P = CLUSTER if len(n) <= len(CLUSTER) else CLUSTER + MORE
        assert len(n) <= len(P)
        r = 2 * (j // 4)
        p, q = axs[r : r + 2, j % 4]
        cat(
            p,
            u,
            l.values,
            {c: P[i] for c, i in zip(n, np.round(np.linspace(0, 8, len(n))).astype(int) if P is CLUSTER else range(len(n)))},
            5,
        )
        p.set_title(VERS[v][0], loc="left")
        for c in n:
            w = (l == c).values
            p.annotate(
                c,
                np.median(u[w], axis=0),
                fontsize=9,
                fontweight="bold",
                color="black",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=.1", fc="white", ec="none", alpha=0.75),
            )
        q.scatter(*u[~L2].T, s=5, c=FADE, lw=0)
        q.scatter(*u[L2].T, s=10, c=RED, lw=0)
        [umap_axes(x) for x in (p, q)]
    for i, s in enumerate("abcd"):
        letter(axs[i, 0], s)
    fig.legend(handles=[dot(RED, "L2 cells (baseline SCT qUMI clustering)")], loc="outside lower center", handletextpad=0.1)


FIGURES = {
    "hierarchy": (9, 4.7),
    "hvg-overlap": (W, 4.6),
    "mean-variance": (W, 10),
    "scree": (W, 3.3),
    "pc1-loadings": (W, 4.6),
    "pc2-loadings": (W, 4.6),
    "pc1-umap": (W, 3.9),
    "pc2-umap": (W, 3.9),
    "umaps": (W, 7.2),
    "leiden-sweep": (W, 5),
    "leiden-umap": (W, 7.6),
    "leiden-hierarchy": (W, 8.2),
    "l2-cells": (W, 3.6),
    "l2-genes": (13.5, 7.2),
    "l2-volcano": (W, 5),
    "l2-markers": (10, 3.1),
    "variants-umap": (W, 23),
    "variants-qsct": (W, 9),
    "variants-residual-variance": (W, 7.6),
    "variants-knn": (W, 6.6),
    "variants-l2": (W, 12.5),
}
for k in sys.argv[1:] or FIGURES:
    themed(k, FIGURES[k], globals()[k.replace("-", "_")])
