# Quasi-UMIs (quminorm; Townes & Irizarry 2020): per cell, the nonzero TPM values are quantile-mapped onto a
# Poisson-lognormal distribution (shape 2) with the cell's own fraction of zeros. TPM, as reads also scale with gene length.
#   Rscript quasi_umis.R <folder with tpm.mtx, genes x cells>
suppressPackageStartupMessages({library(Matrix); library(quminorm)})
folder <- commandArgs(trailingOnly = TRUE)[1]
tpm <- as.matrix(readMM(file.path(folder, "tpm.mtx")))
qumi <- quminorm(tpm, shape = 2, mc.cores = 8)
qumi[is.na(qumi)] <- 0
writeMM(as(round(qumi), "CsparseMatrix"), file.path(folder, "qumi.mtx"))
