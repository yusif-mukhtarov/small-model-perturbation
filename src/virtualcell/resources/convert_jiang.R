#!/usr/bin/env Rscript
# Convert the five Jiang et al. Perturb-seq Seurat objects to H5AD.
#
# X of each output file is the log-normalized "logcounts" assay, which
# virtualcell.core.profiles reads as log1p storage. Existing outputs are kept,
# so an interrupted run resumes with the next file.
#
# Requires R >= 4.5 with Seurat, SingleCellExperiment, rhdf5 and anndataR.
# Usage: convert_jiang.R INPUT_DIRECTORY OUTPUT_DIRECTORY

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("usage: convert_jiang.R INPUT_DIRECTORY OUTPUT_DIRECTORY")
}

required <- c("Seurat", "SingleCellExperiment", "rhdf5", "anndataR")
missing <- required[!vapply(required, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing) > 0) {
  stop(
    paste0(
      "Missing R packages: ", paste(missing, collapse = ", "), ". ",
      "Install them as described in docs/DATASETS.md (R >= 4.5 is required)."
    )
  )
}
suppressPackageStartupMessages(library(SingleCellExperiment))

input_directory <- normalizePath(args[[1]], mustWork = TRUE)
output_directory <- args[[2]]
dir.create(output_directory, recursive = TRUE, showWarnings = FALSE)

files <- list.files(
  input_directory,
  pattern = "^Seurat_object_(IFNG|IFNB|TNFA|INS|TGFB)_Perturb_seq\\.rds$",
  full.names = TRUE
)
if (length(files) != 5) {
  stop(paste0("Expected five Jiang RDS files in ", input_directory, "; found ", length(files)))
}

for (input_path in files) {
  stem <- sub("^Seurat_object_", "", tools::file_path_sans_ext(basename(input_path)))
  output_path <- file.path(output_directory, paste0(stem, ".h5ad"))
  if (file.exists(output_path)) {
    message("[jiang] present: ", output_path)
    next
  }
  message("[jiang] reading ", input_path)
  object <- readRDS(input_path)
  # as.SingleCellExperiment for Seurat objects is exported by Seurat.
  single_cell_experiment <- Seurat::as.SingleCellExperiment(object)
  rm(object)
  invisible(gc())

  # Keep only the log-normalized assay and write it as X.
  assays(single_cell_experiment) <- list(
    logcounts = assay(single_cell_experiment, "logcounts")
  )
  reducedDims(single_cell_experiment) <- list()
  temporary_path <- paste0(output_path, ".tmp")
  anndataR::write_h5ad(single_cell_experiment, temporary_path, x_mapping = "logcounts")
  file.rename(temporary_path, output_path)
  message("[jiang] wrote ", output_path)
}
