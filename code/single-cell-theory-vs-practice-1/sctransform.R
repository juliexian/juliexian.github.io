# SCTransform v2: residual variance of each gene (the HVG statistic) and the Pearson residuals of all genes.
#   Rscript sctransform.R <folder with counts.mtx (genes x cells), genes.txt, cells.txt>
suppressPackageStartupMessages({library(Matrix); library(Seurat); library(sctransform); library(glmGamPoi)})
folder <- commandArgs(trailingOnly = TRUE)[1]
genes <- readLines(file.path(folder, "genes.txt"))
cells <- readLines(file.path(folder, "cells.txt"))
counts <- as(readMM(file.path(folder, "counts.mtx")), "CsparseMatrix")
seurat_names <- gsub("_", "-", genes)                      # Seurat does not allow "_" in gene names
dimnames(counts) <- list(seurat_names, cells)

obj <- CreateSeuratObject(counts, min.cells = 0, min.features = 0)
obj <- SCTransform(obj, vst.flavor = "v2", variable.features.n = 2000, return.only.var.genes = FALSE,
                   seed.use = 1448145, verbose = FALSE)

# Genes without a row in the table are not in the SCTransform model
stats <- SCTResults(obj, assay = "SCT", slot = "feature.attributes")
row <- match(seurat_names, rownames(stats))
write.csv(data.frame(gene = genes, in_model = !is.na(row), residual_variance = stats$residual_variance[row],
                     gmean = stats$gmean[row]),
          file.path(folder, "sct_gene_attr.csv"), row.names = FALSE)

residuals <- GetAssayData(obj, assay = "SCT", layer = "scale.data")
writeLines(genes[match(rownames(residuals), seurat_names)], file.path(folder, "sct_genes.txt"))
con <- file(file.path(folder, "sct_residuals.f32"), "wb")
writeBin(as.vector(as.matrix(residuals)), con, size = 4)
close(con)
