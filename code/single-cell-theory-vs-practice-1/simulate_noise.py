"""Three simulated sources of noise, each on its own, added to the read counts and TPM of the baseline.

    python simulate_noise.py [neighbors | low_gene_dropout | low_gene_bursts ...]      (after embeddings.py baseline)

Noise is drawn per molecule: a cell's molecules are its quasi-UMIs (1 where a gene has reads but no quasi-UMI), each worth that
cell's reads (TPM) per molecule. The rates are assumptions, not fitted to a spatial dataset.
Writes results/<version>/cells.h5ad and gene_noise.csv."""

import sys

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree

from utils import RESULTS, read_qumi

LOW_TPM = 10  # genes with a mean TPM below this are lowly expressed
N_NEIGHBORS = 6
LEAK = (0.1, 0.5)  # share of a cell's transcripts that end up in neighboring cells, uniform per cell
DROPOUT_SHARE, CAPTURE = 0.5, 0.1
BURST_SHARE, BURST_CELLS, BURST_SIZE = 0.25, 0.03, 1.5

a = ad.read_h5ad(RESULTS / "baseline" / "cells.h5ad")
reads = a.X.toarray().astype(np.float64)
tpm = a.layers["tpm"].toarray().astype(np.float64)
molecules = np.where((reads > 0) | (tpm > 0), np.maximum(read_qumi(RESULTS / "baseline").astype(np.int64), 1), 0)
n_cells, n_genes = molecules.shape
low = np.where(tpm.mean(axis=0) < LOW_TPM)[0]
cell, gene = np.nonzero(molecules)


def lognormal_rate(rng, mean):
    return np.clip(mean * np.exp(rng.normal(0, 0.5, n_cells) - 0.5**2 / 2), 0.001, 0.9)


def move_molecules(rng, leak):
    """Random positions for the cells of each tumor; every molecule leaves its cell with the cell's leak rate and lands in one
    of the 6 nearest cells, nearer ones more often. Returns the molecules that stay, and donor, gene and receiver of the rest.
    """
    tumor = a.obs.tumor.astype(str).values
    neighbors, weight = np.zeros((n_cells, N_NEIGHBORS), int), np.zeros((n_cells, N_NEIGHBORS))
    for t in sorted(set(tumor)):
        i = np.where(tumor == t)[0]
        position = rng.random((len(i), 2))
        distance, nearest = cKDTree(position).query(position, N_NEIGHBORS + 1)
        distance, nearest = distance[:, 1:], nearest[:, 1:]  # the first one is the cell itself
        neighbors[i], weight[i] = i[nearest], np.exp(-((distance / distance.mean()) ** 2) / 2)
    cumulative = np.cumsum(weight / weight.sum(axis=1, keepdims=True), axis=1)
    cumulative[:, -1] = 1
    rate = leak(rng)
    leaving = rng.binomial(molecules[cell, gene], rate[cell])
    donor, moved = np.repeat(cell, leaving), np.repeat(gene, leaving)
    receiver = neighbors[donor, (rng.random(len(donor))[:, None] > cumulative[donor]).sum(axis=1)]
    return molecules[cell, gene] - leaving, donor, moved, receiver


def rebuild(X, own, donor=(), moved=(), receiver=()):
    """Reads or TPM after the noise. Moved molecules keep their value relative to the donor's average molecule."""
    value = np.zeros_like(X)
    value[cell, gene] = X[cell, gene] / molecules[cell, gene]
    out = np.zeros_like(X)
    out[cell, gene] = own * value[cell, gene]
    if len(donor):
        average = X.sum(axis=1) / molecules.sum(axis=1)
        received = value[donor, moved] / average[donor] * average[receiver]
        out += sp.csr_matrix((received, (receiver, moved)), shape=X.shape).toarray()
    return out


def round_reads(X):
    return np.where(X > 0, np.maximum(np.round(X), 1), 0)


def neighbors(rng):
    own, *moved = move_molecules(rng, lambda rng: rng.uniform(*LEAK, n_cells))
    return round_reads(rebuild(reads, own, *moved)), rebuild(tpm, own, *moved), np.zeros(n_genes, bool)


def low_gene_dropout(rng):
    move_molecules(rng, lambda rng: lognormal_rate(rng, 0.1))  # not used: only advances rng to the draws of the post
    hit = np.sort(rng.choice(low, round(DROPOUT_SHARE * len(low)), replace=False))
    capture = lognormal_rate(rng, CAPTURE)[:, None]
    probability = np.ones(molecules.shape, np.float32)
    probability[:, hit] = rng.beta(np.repeat(capture * 10, len(hit), 1), np.repeat((1 - capture) * 10, len(hit), 1))
    own = rng.binomial(molecules[cell, gene], probability[cell, gene])
    return round_reads(rebuild(reads, own)), rebuild(tpm, own), np.isin(np.arange(n_genes), hit)


def low_gene_bursts(rng):
    """Sporadic extra molecules, independent of cell state. Frequency and size were set so that these genes vary more than
    others of the same mean."""
    hit = np.sort(rng.choice(low, round(BURST_SHARE * len(low)), replace=False))
    frequency = np.clip(BURST_CELLS * np.exp(rng.normal(0, 0.7, len(hit))), 0.005, 0.4)
    size = BURST_SIZE * np.exp(rng.normal(0, 0.6, len(hit)))
    shape = (n_cells, len(hit))
    extra = (rng.random(shape) < frequency) * (1 + rng.poisson(size * rng.exponential(1, shape)))
    new_reads, new_tpm = reads.copy(), tpm.copy()
    per_molecule = (reads.sum(axis=1) / molecules.sum(axis=1))[:, None]
    new_reads[:, hit] += np.where(extra > 0, np.maximum(np.round(extra * per_molecule), 1), 0)
    new_tpm[:, hit] += extra * (tpm.sum(axis=1) / molecules.sum(axis=1))[:, None]
    return new_reads, new_tpm, np.isin(np.arange(n_genes), hit)


for simulate in [globals()[v] for v in sys.argv[1:]] or (neighbors, low_gene_dropout, low_gene_bursts):
    new_reads, new_tpm, hit = simulate(np.random.default_rng(0))
    new_tpm *= 1e6 / new_tpm.sum(axis=1, keepdims=True)
    out = RESULTS / simulate.__name__
    out.mkdir(parents=True, exist_ok=True)
    b = ad.AnnData(sp.csr_matrix(new_reads.astype(np.float32)), obs=a.obs, var=a.var)
    b.layers["tpm"] = sp.csr_matrix(new_tpm.astype(np.float32))
    b.write_h5ad(out / "cells.h5ad", compression="gzip")
    table = pd.DataFrame(
        {
            "noise": hit,
            "mean_before": reads.mean(axis=0),
            "mean_after": new_reads.mean(axis=0),
            "zeros_before": 100 * (reads == 0).mean(axis=0),
            "zeros_after": 100 * (new_reads == 0).mean(axis=0),
        },
        index=a.var_names,
    )
    table.to_csv(out / "gene_noise.csv")
    print(simulate.__name__, "done", flush=True)
