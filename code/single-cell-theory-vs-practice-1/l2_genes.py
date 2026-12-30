"""Genes that differ between L2 (the putative OPC-AC cluster of SCT qUMI) and all other cells, the OPC-like clusters (L4 and
L6) and the AC-like cluster (L1). Writes results/baseline/l2_vs_{rest,opc,ac}/."""

import anndata as ad
import pandas as pd
import scipy.io
from joblib import Parallel, delayed

from utils import RESULTS, run_r

out = RESULTS / "baseline"
a = ad.read_h5ad(out / "cells.h5ad")
cluster = pd.read_csv(out / "clusters" / "leiden_clusters.csv", index_col=0).qsct_qsct.loc[a.obs_names]


def compare(name, reference):
    folder = out / f"l2_vs_{name}"
    folder.mkdir(exist_ok=True)
    keep = (cluster == "L2") | (cluster.isin(reference) if reference else True)
    scipy.io.mmwrite(folder / "counts.mtx", a.X[keep.values])
    (folder / "genes.txt").write_text("\n".join(a.var_names) + "\n")
    group = cluster[keep].eq("L2").map({True: "test", False: "ref"})
    pd.DataFrame({"tumor": a.obs.tumor[keep].astype(str), "group": group}).to_csv(folder / "cells.csv")
    run_r("deseq2.R", folder, threads=1)
    (folder / "counts.mtx").unlink()


Parallel(n_jobs=3, prefer="threads")(delayed(compare)(*c) for c in (("rest", None), ("opc", ["L4", "L6"]), ("ac", ["L1"])))
