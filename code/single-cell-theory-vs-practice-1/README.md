# Single-cell theory vs practice pt. 1: code

Code behind the blog post
[Single-cell theory vs practice pt. 1](https://juliexian.github.io/posts/single-cell-theory-vs-practice-1.html): how the
selection of highly variable genes (HVGs) shapes the embedding of H3K27M-mutant diffuse midline glioma cells, and whether a
putative OPC–AC transitional cluster is recovered.

`run_all.py` runs the steps in order:

| Script | Step |
|:--|:--|
| `prepare_data.py` | Read counts and TPM of the malignant cells, quality control, developmental hierarchy |
| `embeddings.py` | HVGs of the four workflows, PCA, Harmony, UMAP |
| `simulate_noise.py` | Neighbor transcripts, dropout and extra variance, each on its own |
| `clusters.py` | Leiden clusters, with the resolution chosen by stability (ARI) |
| `l2_genes.py` | Genes up in cluster L2 (DESeq2 on pseudobulk counts) |
| `figures.py` | All figures, written to `assets/blog/single-cell-theory-vs-practice-1/` |

`utils.py` holds the shared settings and helpers. `quasi_umis.R`, `sctransform.R` and `deseq2.R` are called by the Python scripts.

Before HVG selection, `prepare_data.py` sets aside 949 genes that may not become HVGs: 937 whose expression disagrees between the
two published quantifications of the same cells, and 16 that differ between plates of the same tumor (4 are both).

## Data

Put these files into `data/`:

- [GSE102130](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE102130) (Filbin et al. 2018):
  `GSE102130_K27Mproject.RSEM.vh20170621.txt`, unzipped
- [Single Cell Portal](https://portals.broadinstitute.org/single_cell/study/single-cell-analysis-in-pediatric-midline-gliomas-with-histone-h3k27m-mutation)
  (Filbin et al. 2018): `PortalK27M_Metadata.vh20180223.txt`
- [GSE184357](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE184357) (Liu et al. 2022):
  `GSE184357_counts_fresh_preFilter.txt.gz` (TPM), `GSE184357_metadata_fresh_postFilter.txt.gz`, and
  `GSE184357_DMG_raw_counts.tar.gz`, extracted to `raw_counts/`
- `filbin2018_tableS5_programs.tsv`: the gene programs in Table S5 of Filbin et al. 2018, one column per program (`Cellcycle`, `OC`,
  `AC`, `OPC-shared`, `OPC-variable`), tab-separated. Only used to choose which genes are named in the volcano plots.

## Run

Python and R with the packages listed under "Environment" at the end of the post;
[quminorm](https://github.com/willtownes/quminorm) is installed from GitHub. Set `RSCRIPT` if `Rscript` is not on the path.
`WORKERS` sets the number of processes for the clustering (default: up to 48).

```
python run_all.py
```
