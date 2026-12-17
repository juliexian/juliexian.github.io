import pandas as pd
from scipy.stats import spearmanr
from atera_plot import plot_pc_loadings, celltype_labels

# For each of the 2,000 genes, the cell type with the highest mean log-normalized expression
label = celltype_labels(kept)
expr = pd.DataFrame(a.X[:, hvg].toarray(), columns=hv_names).groupby(label).mean().drop(index="Unannotated")
top_type = expr.idxmax()

# The genes that pull hardest in each direction along PC1
o = np.argsort(V[:, 0])
print("positive:", ", ".join(hv_names[o[::-1][:15]]))
print("negative:", ", ".join(hv_names[o[:15]]))
# Left: the loadings; right: each cell's PC1 score against its transcripts per cell, coloured by cell type
plot_pc_loadings(V[:, 0], hv_names, top_type, out="atera-pc1-loadings", n=15, scores=P[:, 0],
                 n_count=kept.n_count.values, cells=kept, rho=spearmanr(P[:, 0], kept.n_count).statistic)
