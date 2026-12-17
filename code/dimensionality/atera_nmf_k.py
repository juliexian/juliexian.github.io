from atera_plot import plot_nmf_k
from atera_utils import consensus_nmf

# NMF input: log-normalized expression of the same 2,000 genes (non-negative, so not centred or scaled)
Xn = a[:, a.var.highly_variable].X
hv_genes = a.var_names[a.var.highly_variable]

# Choosing k (consensus NMF, Kotliar et al. 2019) on 50,000 random cells: for each k, 20 NMF runs from random
# starts; stability = how consistently the runs find the same k programs, error = relative reconstruction error
Xs = Xn[np.random.default_rng(0).choice(Xn.shape[0], 50_000, replace=False)]
ks = list(range(4, 21))
stability, error = zip(*[consensus_nmf(Xs, k) for k in ks])
for k, s, e in zip(ks, stability, error):
    print(f"k = {k:2d}   stability = {s:.3f}   error = {e:.4f}")

plot_nmf_k(ks, stability, error, out="atera-nmf-k", chosen=13)
