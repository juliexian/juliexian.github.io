# Null model with no cell-type structure: every cell expresses gene g at the same share p_g of its transcripts,
# so the expected count is mu_ig = N_i * p_g (N_i = transcripts in cell i, over all genes)
N = kept.n_count.values.astype(np.float64)
p = np.asarray(Xk.sum(axis=0)).ravel() / N.sum()
THETA = 100       # NB dispersion shared by all genes (phi = 1/theta = 0.01)
CLIP = np.sqrt(len(kept))


def pearson_residuals(Y, N, p, theta=np.inf):
    """(observed - expected) / SD under Poisson (theta = inf) or NB(theta); Y is dense cells x genes.
    Residuals are clipped at +/- sqrt(number of cells)."""
    mu = N[:, None] * p[None, :]
    r = (Y - mu) / np.sqrt(mu + mu ** 2 / theta)
    return np.clip(r, -CLIP, CLIP)
