import os
import torch

# UNI2-h features for every kept tile: the frozen model's 1,536-value class token, read from the
# full-resolution H&E (224 px tiles go in unresized; off-tissue pixels set to white). Needs a GPU, the
# timm package and access to the gated MahmoodLab/UNI2-h weights on Hugging Face; the result is cached.
FEAT = "results/uni2_features.npy"
if not os.path.exists(FEAT):
    import tifffile
    import timm
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform
    from PIL import Image

    model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, img_size=224, patch_size=14, depth=24,
                              num_heads=24, init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0,
                              no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
                              reg_tokens=8, dynamic_img_size=True).cuda().eval()
    transform = create_transform(**resolve_data_config(model.pretrained_cfg, model=model))
    img = tifffile.imread(HE_TIF, series=0, level=0)
    kept_tiles = patches[patches.kept]
    sy, sx = H0 / mask.shape[0], W0 / mask.shape[1]             # full-resolution px per mask px

    def tile(y0, x0):
        crop = img[y0:y0 + PATCH_PX, x0:x0 + PATCH_PX].copy()
        mr = np.clip(((y0 + np.arange(PATCH_PX)) / sy).astype(int), 0, mask.shape[0] - 1)
        mc = np.clip(((x0 + np.arange(PATCH_PX)) / sx).astype(int), 0, mask.shape[1] - 1)
        crop[~mask[np.ix_(mr, mc)]] = 255
        return transform(Image.fromarray(crop))

    out = []
    with torch.inference_mode():
        for s in range(0, len(kept_tiles), 64):
            batch = torch.stack([tile(y0, x0) for y0, x0 in kept_tiles[["y0", "x0"]].values[s:s + 64]])
            out.append(model(batch.cuda()).float().cpu().numpy().astype(np.float16))
    os.makedirs("results", exist_ok=True)
    np.save(FEAT, np.vstack(out))
print("UNI2-h features:", np.load(FEAT, mmap_mode="r").shape)
