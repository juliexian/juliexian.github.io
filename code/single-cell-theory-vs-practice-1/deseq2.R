# DESeq2 of cluster L2 ("test") against other cells ("ref"), adjusting for tumor. Fold changes are shrunken with apeglm.
#   Rscript deseq2.R <folder with counts.mtx (cells x genes), genes.txt, cells.csv (tumor, group)>
# Writes pseudobulk.csv (counts summed per tumor and group: the test used) and cells_de.csv (single cells: only for the
# direction of change and the share of cells that detect a gene).
suppressPackageStartupMessages({library(DESeq2); library(Matrix); library(BiocParallel)})
folder <- commandArgs(trailingOnly = TRUE)[1]
register(MulticoreParam(as.integer(Sys.getenv("R_WORKERS", "16"))))
cells <- read.csv(file.path(folder, "cells.csv"), row.names = 1, stringsAsFactors = FALSE)
counts <- t(as(readMM(file.path(folder, "counts.mtx")), "CsparseMatrix"))
dimnames(counts) <- list(readLines(file.path(folder, "genes.txt")), rownames(cells))
cells$tumor <- factor(cells$tumor)
cells$group <- factor(cells$group, levels = c("ref", "test"))

# Genes detected in at least 10% of the cells of either group
detected <- sapply(c("test", "ref"), function(g) Matrix::rowMeans(counts[, cells$group == g] > 0))
keep <- pmax(detected[, "test"], detected[, "ref"]) >= 0.10
counts <- counts[keep, ]

# Single cells, with the settings that the DESeq2 vignette recommends for them
dds <- DESeqDataSetFromMatrix(round(as.matrix(counts)), cells, ~ tumor + group)
dds <- DESeq(dds, test = "LRT", reduced = ~ tumor, minmu = 1e-6, minReplicatesForReplace = Inf,
             fitType = "local", sfType = "poscounts", parallel = TRUE, quiet = TRUE)
shrunken <- lfcShrink(dds, coef = "group_test_vs_ref", type = "apeglm", parallel = TRUE, quiet = TRUE)
write.csv(data.frame(gene = rownames(shrunken), log2FC = shrunken$log2FoldChange, pct_test = detected[keep, "test"]),
          file.path(folder, "cells_de.csv"), row.names = FALSE)

# Pseudobulk: tumors with at least 5 cells in both groups
key <- paste(cells$tumor, cells$group, sep = "|")
n <- table(key)
samples <- names(n)[n >= 5]
tumor <- sub("\\|.*", "", samples)
samples <- samples[tumor %in% names(which(table(tumor) == 2))]
summed <- sapply(samples, function(s) Matrix::rowSums(counts[, key == s, drop = FALSE]))
design <- data.frame(tumor = factor(sub("\\|.*", "", samples)),
                     group = factor(sub(".*\\|", "", samples), levels = c("ref", "test")), row.names = samples)
dds <- DESeq(DESeqDataSetFromMatrix(round(summed), design, ~ tumor + group), quiet = TRUE)
result <- results(dds, name = "group_test_vs_ref")
shrunken <- lfcShrink(dds, coef = "group_test_vs_ref", type = "apeglm", quiet = TRUE)
write.csv(data.frame(gene = rownames(result), log2FC = shrunken$log2FoldChange, padj = result$padj),
          file.path(folder, "pseudobulk.csv"), row.names = FALSE)
