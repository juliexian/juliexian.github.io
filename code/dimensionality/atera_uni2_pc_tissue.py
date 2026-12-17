from atera_plot import plot_tile_pc_tissue

# UNI2-h PC2-5 on the tissue, next to the H&E: whole section and the same 1 mm zoom as before
plot_tile_pc_tissue(S, var, tiles, PATCH_PX * UM_PER_PX, cells, DATA, comps=[2, 3, 4, 5], out="atera-uni2-pc-tissue")
