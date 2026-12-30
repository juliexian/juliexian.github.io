"""Read counts and TPM of the malignant cells of Filbin et al. 2018, quality control, and the developmental hierarchy.

Writes results/baseline/{cells.h5ad, excluded_genes.csv} and results/hierarchy_coordinates.csv."""

import re

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import false_discovery_control, mannwhitneyu, median_abs_deviation

from utils import DATA, RESULTS

# Tumor: prefix of its cells in the Liu et al. count files, the count files, its name in the Liu et al. metadata
TUMORS = {
    "BCH1126": ("BT_1126", ["BCH1126"], "BT1126"),
    "BCH836": ("BT_836", ["BCH836", "BCH836_2"], "BT836"),
    "BCH869": ("BT_869", ["BCH869", "BCH869_2"], "BT869"),
    "MUV1": ("MUV_001", ["MUV1"], "MUV1"),
    "MUV5": ("MUV_005", ["MUV5", "MUV5_2"], "MUV5"),
    "MUV10": ("MUV_010", ["MUV10", "MUV10_2"], "MUV10"),
}

# ---------------------------------------------------------------- cells of Filbin et al. 2018 and their labels
tpm_filbin = pd.read_csv(DATA / "GSE102130_K27Mproject.RSEM.vh20170621.txt", sep="\t", index_col=0)
obs = pd.read_csv(DATA / "PortalK27M_Metadata.vh20180223.txt", sep="\t", index_col=0, skiprows=[1])
obs = obs.loc[[c for c in tpm_filbin.columns if c.split("-")[0] in TUMORS]]
obs["tumor"] = obs.index.str.split("-").str[0]
obs = obs[obs.Type == "Malignant"].copy()


def liu_name(cell):
    tumor, plate, well = re.match(r"^(.+)-P(\d+)-([A-H]\d{2})$", cell).groups()
    return f"{TUMORS[tumor][2]}.P{int(plate)}.{well}"


obs["liu_cell"] = [liu_name(c) for c in obs.index]
liu = pd.read_csv(DATA / "GSE184357_metadata_fresh_postFilter.txt.gz", sep="\t", index_col=0)
obs["state"] = liu.annotation.str.strip().reindex(obs.liu_cell).values

# ---------------------------------------------------------------- RSEM expected read counts of the same cells (Liu et al. 2022)
blocks = []
for tumor, (prefix, files, _) in TUMORS.items():
    for f in files:
        block = pd.read_csv(DATA / "raw_counts" / f"cm_counts_{f}.csv", index_col=0)
        block.columns = [tumor + c[len(prefix) :] for c in block.columns]
        blocks.append(block)
counts = pd.concat(blocks, axis=1)[obs.index]
Y = np.round(counts.values.T.astype(np.float32))  # expected counts are fractional
genes = counts.index

# ---------------------------------------------------------------- QC: 3 MADs per tumor on reads, genes and % mitochondrial reads
total = Y.sum(axis=1).astype(np.float64)
obs["n_genes"] = (Y > 0).sum(axis=1)
metrics = {
    "reads": (np.log10(total), "both"),
    "genes": (np.log10(obs.n_genes.values), "both"),
    "mitochondrial": (100 * Y[:, genes.str.startswith("MT-")].sum(axis=1) / total, "upper"),
}
keep = np.ones(len(obs), dtype=bool)
for x, tail in metrics.values():
    for t in TUMORS:
        k = (obs.tumor == t).values
        median, mad = np.median(x[k]), median_abs_deviation(x[k], scale="normal")
        keep[k] &= x[k] <= median + 3 * mad
        if tail == "both":
            keep[k] &= x[k] >= median - 3 * mad
print(f"{keep.sum():,} of {len(obs):,} malignant cells pass QC")
obs, Y = obs[keep], Y[keep]
detected = (Y > 0).sum(axis=0) >= 3
genes, Y = genes[detected], Y[:, detected]

# TPM of the same alignment (Liu et al. 2022)
use = set(obs.liu_cell)
tpm = pd.read_csv(
    DATA / "GSE184357_counts_fresh_preFilter.txt.gz",
    sep="\t",
    index_col=0,
    usecols=lambda c: c in use or c.startswith("Unnamed"),
)
T = tpm.reindex(index=genes, columns=obs.liu_cell).values.T.astype(np.float32)

out = RESULTS / "baseline"
out.mkdir(parents=True, exist_ok=True)
a = ad.AnnData(sp.csr_matrix(Y), obs=obs[["tumor", "state"]].astype(str), var=pd.DataFrame(index=pd.Index(genes, name=None)))
a.layers["tpm"] = sp.csr_matrix(T)
a.write_h5ad(out / "cells.h5ad", compression="gzip")

# ---------------------------------------------------------------- hierarchy (Filbin et al. 2018, Fig. 2C), from the published scores
lineage = obs["OC-like"] - obs["AC-like"]
stemness = obs["OPC-like"] - np.maximum(obs["OC-like"], obs["AC-like"])
hierarchy = pd.DataFrame({"tumor": obs.tumor, "state": obs.state, "lineage": lineage, "stemness": stemness})
hierarchy.to_csv(RESULTS / "hierarchy_coordinates.csv")

# ---------------------------------------------------------------- genes that may not become HVGs
# (1) Expression disagrees between the two published quantifications of the same cells (r < 0.5, detected in >= 5% of cells)
shared = np.intersect1d(genes, tpm_filbin.index)
A = np.log2(tpm_filbin.loc[shared, obs.index].values.T.astype(np.float32) / 10 + 1)
B = np.log2(T[:, genes.get_indexer(shared)].astype(np.float64) / 10 + 1)
za, zb = A - A.mean(axis=0), B - B.mean(axis=0)
norm = np.sqrt((za**2).sum(axis=0) * (zb**2).sum(axis=0))
r = np.where(norm > 0, (za * zb).sum(axis=0) / np.where(norm > 0, norm, 1), 0)
common = 100 * np.maximum((A > 0).mean(axis=0), (B > 0).mean(axis=0)) >= 5
discordant = genes.isin(shared[common & (r < 0.5)])

# (2) Expression differs between groups of plates of the same tumor, within OPC-like cells, in >= 2 of 3 tumors
plates = obs.index.str.rsplit("-", n=1).str[0].isin(["BCH836-P08", "BCH836-P09", "BCH869-P01", "BCH869-P07", "MUV5-P02"])
opc = obs.state.str.startswith("OPC-like").values
total = Y.sum(axis=1, dtype=np.float64)
E = np.log2(Y / total[:, None] * np.median(total) + 1)
up, down = np.zeros(len(genes), int), np.zeros(len(genes), int)
for t in ("BCH836", "BCH869", "MUV5"):
    k = opc & (obs.tumor == t).values
    x, y = E[k & plates], E[k & ~plates]
    change = x.mean(axis=0) - y.mean(axis=0)
    padj = false_discovery_control(np.nan_to_num(mannwhitneyu(x, y, axis=0).pvalue, nan=1))
    up += (change > 1) & (padj < 0.05)
    down += (change < -1) & (padj < 0.05)
plate_gene = (up >= 2) | (down >= 2)
excluded = pd.DataFrame({"discordant": discordant, "plate_gene": plate_gene}, index=genes)
excluded[excluded.any(axis=1)].to_csv(out / "excluded_genes.csv")
print(f"{len(genes):,} genes, {excluded.any(axis=1).sum()} of them may not become HVGs")
