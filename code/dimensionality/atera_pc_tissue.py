from atera_plot import plot_pc_nmf_tissue

# PC1 on the cell segmentation (whole tissue and a 1 mm zoom) and the proximal-tubule cells in the same zoom (top);
# usage of the three proximal-tubule NMF programs, F1, F2 and F6, in the same zoom (bottom)
plot_pc_nmf_tissue(P, W, H, hv_genes, cells, DATA, factors=[1, 2, 6], out="atera-pc-tissue")
