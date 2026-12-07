# Training image for openpi (pi0.5) on CHTC.
#
# openpi at a pinned commit, installed from its own uv.lock into /opt/venv (JAX with
# CUDA 12, flax, orbax, and the old lerobot that reads v2.1 datasets).  Our code
# (training/badfish_openpi) is NOT in the image: it arrives as the staging code
# tarball and goes on PYTHONPATH (training/cluster/train.sh), so code changes need
# no rebuild.  openpi's scripts/ (train.py, compute_norm_stats.py) are kept at
# /opt/openpi/scripts for badfish_openpi to load.
#
# Build and push from the repo root (Apple Silicon needs --platform):
#   docker login -u labiosa
#   docker buildx build --platform linux/amd64 -f training/Dockerfile \
#       -t labiosa/badfish_openpi:0.1.0 --push training
# Bump the tag on every rebuild (and in training/cluster/train.sub): execute nodes
# may serve a stale cached image for a reused tag.
#
# Two stages as in learning_to_act_while_thinking/Dockerfile: the runtime stage gets
# the finished venv via COPY --chmod (one layer), not the build leftovers.

ARG BASE_IMAGE=ghcr.io/astral-sh/uv:python3.11-bookworm-slim

FROM ${BASE_IMAGE} AS builder

# The converter venv (preprocessing/requirements-openpi.txt) pins lerobot to the commit
# this openpi commit pins; change both together.
ARG OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479

# git for the git-sourced lerobot dependency; compilers for the few sdists (evdev, ...).
RUN apt-get update && apt-get install -y --no-install-recommends \
    git git-lfs build-essential clang ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ENV GIT_LFS_SKIP_SMUDGE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

RUN git clone https://github.com/Physical-Intelligence/openpi.git /opt/openpi && \
    git -C /opt/openpi checkout ${OPENPI_COMMIT}

WORKDIR /opt/openpi
# --no-editable: openpi and openpi-client go into site-packages, so the runtime stage
# needs only the venv (plus scripts/).  The python 3.11 interpreter comes from the base image.
RUN uv venv --python /usr/local/bin/python3.11 /opt/venv && \
    uv sync --frozen --no-dev --no-editable && \
    python -c "import openpi, openpi.training.config, jax, flax, orbax.checkpoint; \
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset; print('openpi ok, JAX', jax.__version__)"

RUN find /opt/venv -name "*.a" -delete && \
    find /opt/venv -name "__pycache__" -type d -prune -exec rm -rf {} + && \
    du -sh /opt/venv


# --- runtime -------------------------------------------------------------------------
FROM ${BASE_IMAGE}

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    OPENPI_DIR=/opt/openpi

# 777 because HTCondor runs the job as an arbitrary non-root user.
COPY --from=builder --chmod=777 /opt/venv /opt/venv
COPY --from=builder /opt/openpi/scripts /opt/openpi/scripts

WORKDIR /workspace
CMD ["/bin/bash"]
