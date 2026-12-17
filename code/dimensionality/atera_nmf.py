from atera_plot import plot_nmf_factors
from atera_utils import nmf_programs

# NMF on all cells with k = 13: the most stable k above 5, after which more factors barely lower the error.
# W: cells x factors (how much each cell uses each program); H: factors x genes (each program's gene weights)
W, H = nmf_programs(Xn, k=13)
for i in range(H.shape[0]):
    print(f"F{i + 1}:", ", ".join(hv_genes[np.argsort(-H[i])[:8]]))

# Mean usage per cell type, with each factor's top genes
plot_nmf_factors(W, H, hv_genes, kept, out="atera-nmf-factors")
