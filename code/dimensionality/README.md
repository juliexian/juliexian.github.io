# Dimensionality: code

Code behind the blog post [Dimensionality](https://juliexian.github.io/posts/dimensionality.html): PCA and NMF of
spatial gene expression, PCA of histology features, and how the two compare across one kidney section.

- `run_all.py` runs every script in order and writes the figures to `assets/blog/dimensionality/`.
- `atera_*.py` each make one figure or one step of the analysis. They share variables, so run them through `run_all.py`.
- `atera_utils.py` holds the analysis helpers and `atera_plot.py` the plotting functions.

## Data

Download the [10x Genomics Atera human kidney dataset](https://www.10xgenomics.com/datasets/atera-wta-ffpe-human-nd-kidney)
into `data/atera-kidney/`: the `outs/` folder, the H&E image (`*_he_image.ome.tif`) and its alignment file
(`*_he_imagealignment.csv`).

The histology features come from [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h), which needs approved access on
Hugging Face and a GPU. They are computed once and saved to `results/uni2_features.npy`.

## Run

Python 3.10 with the packages listed under "Environment" at the end of the post (note `zarr` below version 3). Uses up
to 20 CPU cores.

```
python run_all.py
```
