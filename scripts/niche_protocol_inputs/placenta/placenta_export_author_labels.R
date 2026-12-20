# Export per-cell metadata (barcode, donor, tissue, annotation levels) from the authors' single-cell Seurat
# object (Figshare 10.6084/m9.figshare.31489183 v2, FMI-singlecell-20patients-2026.rds). Counts are not exported:
# the reference keeps using the GEO count matrices, joined to these labels by library and barcode.
# Usage: Rscript placenta_export_author_labels.R <rds> <out_dir>
args <- commandArgs(trailingOnly = TRUE)
suppressPackageStartupMessages(library(SeuratObject))
obj <- readRDS(args[1])
dir.create(args[2], showWarnings = FALSE, recursive = TRUE)
meta <- obj@meta.data
meta <- cbind(cell = rownames(meta), meta)
cat("class:", class(obj), "\ncells:", nrow(meta), "\nassays:", paste(names(obj@assays), collapse = ", "), "\n")
cat("metadata columns:\n"); print(colnames(meta))
for (col in grep("CellType|celltype|annot|Tissue|tissue|donor|Donor|patient|Condition|orig.ident|sample", colnames(meta), value = TRUE)) {
  v <- meta[[col]]
  if (length(unique(v)) <= 80) { cat("\n==", col, "\n"); print(sort(table(v), decreasing = TRUE)) }
}
cat("\nexample cell names:\n"); print(head(meta$cell, 5)); print(tail(meta$cell, 5))
write.csv(meta, gzfile(file.path(args[2], "author_cell_metadata.csv.gz")), row.names = FALSE)
cat("written", file.path(args[2], "author_cell_metadata.csv.gz"), "\n")
