"""Run the whole analysis in order: data, embeddings, simulated noise, clusters, genes of cluster L2, figures."""

import os
import subprocess
import sys

from utils import HERE

BASELINE_COUNTS = ["baseline", "500hvg", "1000hvg", "5000hvg", "10000hvg"]
SIMULATIONS = ["neighbors", "low_gene_dropout", "low_gene_bursts"]
STEPS = [
    ("prepare_data.py",),
    ("embeddings.py", *BASELINE_COUNTS),
    ("simulate_noise.py", *SIMULATIONS),
    ("embeddings.py", *SIMULATIONS),
    ("clusters.py",),
    ("l2_genes.py",),
    ("figures.py",),
]
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(v, "4")  # several workflows run at once
for script, *args in STEPS:
    print("==", script, *args, flush=True)
    subprocess.run([sys.executable, str(HERE / script), *args], check=True)
