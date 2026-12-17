from atera_plot import plot_crossmodal_heatmap, plot_crossmodal_pc1

# Do the leading histology PCs (UNI2-h PC1-5) follow any of the first 10 expression PCs? (tile means, as above)
hist_pcs, expr_pcs = [1, 2, 3, 4, 5], list(range(1, 11))
R = np.array([[spearmanr(S[use, h - 1], expr.loc[use, e - 1]).statistic for e in expr_pcs] for h in hist_pcs])
for h, row in zip(hist_pcs, R):
    j = np.abs(row).argmax()
    print(f"UNI2-h PC{h}: strongest with expression PC{expr_pcs[j]} (rho = {row[j]:.2f})")
plot_crossmodal_heatmap(R, hist_pcs, expr_pcs, len(use), out="atera-crossmodal-pcs")

# UNI2-h PC2 against the two expression PCs it follows most closely (PC2 and PC10)
for e in (2, 10):
    plot_crossmodal_pc1(S[use, 1], expr.loc[use, e - 1].values, R[1, e - 1], P, S, tiles, PATCH_PX * UM_PER_PX,
                        cells, DATA, out=f"atera-crossmodal-uni2pc2-pc{e}", expr_name=f"NB Pearson-residual PC{e}",
                        ec=e, hc=2)
