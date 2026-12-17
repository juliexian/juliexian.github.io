import numpy as np
from scipy.stats import kurtosis, shapiro, skew
from atera_plot import plot_feature_shapes

# UNI2-h features: the frozen model's 1,536-value class token for every kept 224 x 224 px tile of the
# full-resolution H&E (off-tissue pixels set to white), computed on a GPU and saved as tiles x features
F = np.load("results/uni2_features.npy").astype(np.float32)
print(f"{F.shape[0]:,} tiles x {F.shape[1]:,} features; {(F < 0).mean():.0%} of values are negative")

# Is each feature normally distributed across patches? Shapiro-Wilk W per feature (1 = normal) on 5,000 random patches
rows = np.random.default_rng(0).choice(F.shape[0], 5000, replace=False)
Xs = F[rows].astype(np.float64)
Wsw = np.array([shapiro(x).statistic for x in Xs.T])
print(f"Shapiro-Wilk W: median {np.median(Wsw):.3f}, range {Wsw.min():.3f}-{Wsw.max():.3f}")

# Shape of each feature on the same patches: skew (asymmetry) and excess kurtosis (heavy tails; both 0 for a normal)
sk, ku = skew(Xs, axis=0), kurtosis(Xs, axis=0)
print(f"{((np.abs(sk) <= 0.5) & (ku <= 1)).mean():.0%} of features have |skew| <= 0.5 and excess kurtosis <= 1")

# One example each of a near-normal, a skewed, a heavy-tailed and a skewed + heavy-tailed feature
examples = [("Near normal", np.argmax(Wsw)),
            ("Skewed", np.argmax(np.where(np.abs(ku) < 0.5, np.abs(sk), -np.inf))),
            ("Heavy tails", np.argmax(np.where(np.abs(sk) < 0.2, ku, -np.inf))),
            ("Skewed + heavy tails", np.argmin(Wsw))]
plot_feature_shapes(Xs, sk, ku, examples, out="atera-uni2-shapes")
