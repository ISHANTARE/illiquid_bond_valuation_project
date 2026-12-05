# bondval: runs the end-to-end pipeline on the committed full store (`make run`).
# Base images are pinned by digest (the tags can be re-pushed). Debian packages are not version-pinned on purpose:
# bookworm's mirrors drop superseded versions, so an exact apt pin would eventually make the build itself fail.
FROM python:3.12.8-slim-bookworm@sha256:2199a62885a12290dc9c5be3ca0681d367576ab7bf037da120e564723292a2f0

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 make \
 && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.10.9@sha256:10902f58a1606787602f303954cea099626a4adb02acbac4c69920fe9d278f82 /uv /bin/uv

ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    MPLBACKEND=Agg \
    NUMBA_CACHE_DIR=/tmp/numba

WORKDIR /app
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY tools ./tools
COPY data/processed ./data/processed
COPY data/sample ./data/sample
COPY docs ./docs
COPY Makefile ./
RUN uv sync --frozen --no-dev

# the venv is final: never re-sync (or pull dev deps) at run time
ENV UV_NO_SYNC=1
CMD ["make", "run"]
