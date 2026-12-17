from atera_plot import plot_tissue_patches
from atera_utils import read_he, tile_grid, tissue_mask

HE_TIF = f"{DATA}/Atera_v1_WTA_Kidney_non_diseased_FFPE_he_image.ome.tif"
UM_PER_PX = 0.2738      # full-resolution H&E pixel size (level 0)
PATCH_PX = 224          # UNI2-h input size: 224 px = 61 µm, so tiles go to the model without resizing
MASK_LEVEL = 3          # pyramid level used for the tissue mask (8x smaller, ~2.2 µm/px)
MIN_TISSUE = 0.10       # keep tiles that are at least 10% tissue

# Tissue mask on a smaller pyramid level of the H&E (Otsu threshold on saturation)
(H0, W0), thumb = read_he(HE_TIF, MASK_LEVEL)
scale = W0 / thumb.shape[1]
mask, otsu = tissue_mask(thumb)

# Non-overlapping 224 x 224 px tiles over the full-resolution image; keep those that are at least 10% tissue
patches = tile_grid((H0, W0), mask, scale, PATCH_PX, MIN_TISSUE)
print(f"H&E: {W0:,} x {H0:,} px at {UM_PER_PX} µm/px; Otsu threshold {otsu:.3f}; "
      f"{patches.kept.sum():,} of {len(patches):,} tiles are >= {MIN_TISSUE:.0%} tissue")

plot_tissue_patches(thumb, mask, otsu, patches[patches.kept], scale, PATCH_PX, UM_PER_PX, out="atera-tissue-patches")
