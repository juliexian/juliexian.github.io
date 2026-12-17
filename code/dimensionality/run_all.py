"""Runs every script behind the Dimensionality post, in order. The scripts share variables, like the cells of a
notebook, so they run in one namespace. Figures go to assets/blog/dimensionality/ (or $ATERA_FIG_DIR).

    python run_all.py        # about 1 hour; see README.md for the data and packages
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("ATERA_FIG_DIR", str(HERE.parents[1] / "assets" / "blog" / "dimensionality"))
os.chdir(HERE)                                  # data/ and results/ are relative to this folder

STEPS = """
atera_celltypes atera_zeros atera_mean_variance
atera_pearson_residuals atera_pearson_pca atera_pr_scree atera_pr_scatter atera_pc1_loadings
atera_nmf_k atera_nmf atera_pc_tissue
atera_tissue_patches atera_uni2_extract atera_uni2_distribution atera_uni2_correlation
atera_uni2_pc_blocks atera_uni2_scree
atera_crossmodal_pc1 atera_crossmodal_composition atera_uni2_pc_tissue atera_crossmodal_pcs
""".split()

namespace = {}
for step in STEPS:
    print(f"\n== {step}", flush=True)
    exec(compile(Path(f"{step}.py").read_text(), f"{step}.py", "exec"), namespace)
