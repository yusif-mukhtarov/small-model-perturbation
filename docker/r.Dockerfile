# R environment for the one-time conversion of the Jiang et al. Seurat objects.
# anndataR needs R >= 4.5. Build from the repository root:
#   docker build -f docker/r.Dockerfile -t virtualcell-r .
FROM rocker/r-ver:4.5.1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       libxml2-dev libglpk-dev libhdf5-dev libcurl4-openssl-dev libssl-dev \
       libpng-dev libfontconfig1-dev libharfbuzz-dev libfribidi-dev \
       libfreetype6-dev libtiff5-dev libjpeg-dev zlib1g-dev libgsl-dev cmake \
       libgit2-dev \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /root/.R \
    && printf 'CFLAGS += -Wno-error=format-security -Wno-format-security\nCXXFLAGS += -Wno-error=format-security\n' > /root/.R/Makevars

RUN R -q -e 'options(Ncpus = parallel::detectCores()); install.packages(c("Seurat", "BiocManager"))' \
    && R -q -e 'library(Seurat)'
RUN R -q -e 'options(Ncpus = parallel::detectCores()); BiocManager::install(c("SingleCellExperiment", "rhdf5", "HDF5Array", "anndataR"), ask = FALSE, update = FALSE)' \
    && R -q -e 'library(Seurat); library(SingleCellExperiment); library(anndataR)'

COPY src/virtualcell/resources/convert_jiang.R /opt/convert_jiang.R
ENV HOME=/tmp
WORKDIR /work
ENTRYPOINT ["Rscript", "/opt/convert_jiang.R"]
