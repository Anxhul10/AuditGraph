# syntax=docker/dockerfile:1
#
# Two images from one file:
#   docker build --target backend  -t auditgraph-backend .
#   docker build --target frontend -t auditgraph-frontend .
# No secrets are copied or passed as build arguments; configuration (including
# GROQ_API_KEY) is supplied at run time through environment variables.

# --- Backend: FastAPI + uvicorn ---------------------------------------------------------
FROM python:3.12-slim-bookworm AS backend

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first (cached unless the lock file changes), then the application.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY config ./config
COPY src ./src
RUN uv sync --locked --no-dev

RUN groupadd --system auditgraph \
    && useradd --system --gid auditgraph --home-dir /app --shell /usr/sbin/nologin auditgraph \
    && mkdir -p /data/app /data/financial \
    && chown -R auditgraph:auditgraph /data/app

USER auditgraph
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

CMD ["uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]

# --- Frontend build ---------------------------------------------------------------------
FROM node:22-alpine AS frontend-build

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
# The browser calls the API on the same origin; nginx forwards /api to the backend.
ENV VITE_API_BASE_URL=/api
RUN npm run build

# --- Frontend: static files + API proxy -------------------------------------------------
FROM nginxinc/nginx-unprivileged:1.27-alpine AS frontend

# Rendered into /etc/nginx/conf.d at start-up, with the container's DNS resolver.
COPY docker/nginx.conf.template /etc/nginx/templates/default.conf.template
COPY --from=frontend-build /frontend/dist /usr/share/nginx/html
ENV NGINX_ENTRYPOINT_LOCAL_RESOLVERS=1

EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD ["wget", "-q", "-O", "/dev/null", "http://127.0.0.1:8080/healthz"]
