# ==========================================
# Builder 
# ==========================================
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/
COPY --from=hashicorp/terraform:1.10.5 /bin/terraform /usr/local/bin/terraform

ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    TF_PLUGIN_CACHE_DIR=/opt/terraform/plugin-cache \
    PATH="/opt/venv/bin:$PATH"

# Pre-cache the Terraform AWS Provider Plugin (v5.0) and Lockfile
RUN mkdir -p ${TF_PLUGIN_CACHE_DIR} /opt/terraform/warmup \
    && printf 'terraform {\n  required_providers {\n    aws = {\n      source  = "hashicorp/aws"\n      version = "~> 5.0"\n    }\n  }\n}\n' > /opt/terraform/warmup/main.tf \
    && terraform -chdir=/opt/terraform/warmup init -no-color \
    && cp /opt/terraform/warmup/.terraform.lock.hcl /opt/terraform/.terraform.lock.hcl \
    && rm -rf /opt/terraform/warmup \
    && chmod -R 755 /opt/terraform


WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev --no-cache && checkov --version

# ==========================================
# Local Dev 
# ==========================================
FROM builder AS dev

RUN uv sync --frozen --no-install-project --no-cache

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "app", "--reload-dir", "frontend"]

# ==========================================
# Production Runtime 
# ==========================================
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    TF_PLUGIN_CACHE_DIR=/opt/terraform/plugin-cache \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser

# Copy venv, Terraform binary, and pre-cached AWS provider plugin from builder
COPY --from=builder --chown=appuser:appuser /opt/venv /opt/venv
COPY --from=builder /usr/local/bin/terraform /usr/local/bin/terraform
COPY --from=builder --chown=appuser:appuser /opt/terraform /opt/terraform

COPY --chown=appuser:appuser . .
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
