import numpy as np
import pandas as pd
from atera_plot import plot_celltypes
from atera_utils import load_cells, qc_keep

DATA = "data/atera-kidney"

# Cell table: gene counts, cell centroids (µm) and 10x's pan-human Azimuth labels
g, X, cells = load_cells(DATA)

# QC: drop cells more than 3 MADs below the median of log transcripts or log genes per cell
cells["kept"] = qc_keep(cells)
print(f"{cells.kept.sum():,} of {len(cells):,} cells pass QC")

# H&E and cell types on the cell segmentation: whole tissue and a 1 mm zoom
plot_celltypes(cells, DATA, out="atera-celltypes")
