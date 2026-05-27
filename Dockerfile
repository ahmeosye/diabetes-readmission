# Multi-stage Dockerfile for diabetes readmission prediction service
# Stage 1: dependency installation
# Stage 2: slim runtime image

# ---- Stage 1: builder ----
FROM python:3.11-slim AS builder

WORKDIR /build

# Install uv for fast, reproducible dependency installation
COPY --from=ghcr.io/astral-sh/uv:0.6.17 /uv /usr/local/bin/uv

# Copy dependency manifests first (layer-cache friendly)
COPY pyproject.toml uv.lock ./

# Install all dependencies into /build/.venv (no project source yet)
RUN uv sync --frozen --no-install-project --extra dev

# ---- Stage 2: runtime ----
FROM python:3.11-slim AS runtime

# Non-root user for security
RUN groupadd --gid 1001 appgroup && \
    useradd --uid 1001 --gid appgroup --shell /bin/bash --create-home appuser

WORKDIR /app

# Copy the venv from builder (avoids re-installing in runtime image)
COPY --from=builder /build/.venv /app/.venv

# Copy source code
COPY src/ ./src/
COPY api/ ./api/
COPY configs/ ./configs/

# The artifacts directory is bind-mounted at runtime (see docker-compose.yml).
# We create the directory so the mount point exists even without compose.
RUN mkdir -p /app/artifacts && chown -R appuser:appgroup /app

USER appuser

# Add venv to PATH
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ARTIFACT_DIR=/app/artifacts \
    MODEL_VERSION=v0.1.0

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')" || exit 1

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
