from scipy.cluster.hierarchy import fcluster, leaves_list, linkage
from atera_plot import plot_feature_values

# Pearson correlation between every pair of the 1,536 features, across the 15,482 tiles
F = F.astype(np.float64)
Z = (F - F.mean(axis=0)) / F.std(axis=0)
C = (Z.T @ Z) / len(Z)

# Order the features by hierarchical (Ward) clustering of their correlation profiles; cut the tree into 6 blocks
link = linkage(C, "ward")
order = leaves_list(link)
blocks = fcluster(link, 6, "maxclust")

# (a) normality of each feature, (b) the correlation matrix in clustered order
plot_feature_values(Wsw, C, order, out="atera-uni2-features")
