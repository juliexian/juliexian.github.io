from atera_plot import plot_scree

# Variance explained per PC of the centred UNI2-h features (var from the SVD above)
plot_scree(var, "Histology: PCA of 1,536 UNI2-h features", out="atera-uni2-scree")
