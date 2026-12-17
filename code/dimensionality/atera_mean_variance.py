from atera_plot import plot_mean_variance

# Per-gene mean and variance of raw counts across QC-kept cells
mean = np.asarray(Xk.mean(axis=0)).ravel()
var = np.asarray(Xk.power(2).mean(axis=0)).ravel() - mean ** 2

# NB dispersion by method of moments: variance = mean + mean²/θ, so θ = mean² / (variance − mean);
# median over genes with mean > 0.01 (raw counts, so θ also absorbs cell-to-cell differences in transcript count)
use = (mean > 0.01) & (var > mean)
theta = np.median(mean[use] ** 2 / (var[use] - mean[use]))

plot_mean_variance(mean, var, theta, out="atera-mean-variance")
