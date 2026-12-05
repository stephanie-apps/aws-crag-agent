# ==========================================
# Builder 
# ==========================================
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

ENV UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev
RUN uv run python -m spacy download en_core_web_sm && \
    uv run python -m spacy download zh_core_web_sm

COPY . .
RUN uv sync --frozen --no-dev


# ==========================================
# Production Runtime 
# ==========================================
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

RUN useradd --create-home --shell /bin/bash appuser
COPY --from=builder --chown=appuser:appuser /app /app
USER appuser

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]


# ==========================================
# Local Dev 
# ==========================================
FROM builder AS dev

RUN uv sync --frozen --no-cache --inexact

#COPY entrypoint.sh /app/entrypoint.sh
# chmod +x /app/entrypoint.sh

#ENTRYPOINT ["/app/entrypoint.sh"]

EXPOSE 8000
CMD ["uv", "run", "--no-sync", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload", "--reload-dir", "app", "--reload-dir", "frontend"]
