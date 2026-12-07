# syntax=docker/dockerfile:1
FROM python:3.11-slim

# uv installs the exact versions pinned in uv.lock (CPU-only torch on Linux).
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv

# The virtualenv lives outside /app so the dev service's bind mount (.:/app) cannot hide it.
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so code changes do not invalidate this layer.
COPY pyproject.toml uv.lock ./
# The cache mount keeps uv's download cache out of the image (it would double its size).
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project

COPY src/ ./src/
COPY config/ ./config/
COPY models/ ./models/
COPY run_setup.py run_train.py run_inference.py entrypoint.sh ./

RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked && chmod +x entrypoint.sh

ENV RUNNING_IN_DOCKER=1

EXPOSE 8000

ENTRYPOINT ["./entrypoint.sh"]
CMD ["api"]
