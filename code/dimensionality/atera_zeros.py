from atera_plot import categorical, plot_transcript_counts

# Transcripts and genes detected per QC-kept cell, and the share of cells that detect each gene
kept = cells[cells.kept].reset_index(drop=True)
Xk = X[cells.kept.values].tocsc()
genes = g["var/feature_name"][:][categorical(g["var/feature_type"]) == "Gene Expression"]
print(f"{1 - Xk.nnz / np.prod(Xk.shape):.1%} of all cell x gene counts are 0")

det_frac = Xk.getnnz(axis=0) / Xk.shape[0]                      # fraction of cells with at least one count
for t in (0.01, 0.05):
    print(f"{(det_frac < t).mean():.0%} of genes detected in < {t:.0%} of cells")

plot_transcript_counts(kept, det_frac, out="atera-zeros")
