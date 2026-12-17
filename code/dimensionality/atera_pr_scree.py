from atera_plot import plot_scree

# Share of the total residual variance captured by each of the first 50 PCs
plot_scree(var_ratio, "Expression: NB Pearson-residual PCA", out="atera-pr-scree")
