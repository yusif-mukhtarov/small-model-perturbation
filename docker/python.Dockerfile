# Python environment for training, evaluation and the appendix experiments.
# Build from the repository root:
#   docker build -f docker/python.Dockerfile -t virtualcell .
FROM python:3.12-slim-bookworm

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/virtualcell
COPY requirements.txt .
# PyTorch and its CUDA wheels are several gigabytes; allow slow connections.
RUN pip install --no-cache-dir --timeout 300 --retries 10 -r requirements.txt
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY experiments ./experiments
COPY scripts ./scripts
RUN pip install --no-cache-dir --no-deps .

# PyTorch looks up the user name; containers started with --user UID may have
# no passwd entry, so name the user through the environment.
ENV PYTHONHASHSEED=0 USER=virtualcell LOGNAME=virtualcell HOME=/tmp
WORKDIR /work
CMD ["virtualcell", "--help"]
