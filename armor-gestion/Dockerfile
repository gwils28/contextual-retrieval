# Image for the Armor API and the reranker service (same code, different command).
# Build from the repository root: docker compose -f armor-gestion/docker-compose.yml build
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 HF_HOME=/models
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY armor-gestion/pyproject.toml armor-gestion/README.md ./armor-gestion/
COPY armor-gestion/src ./armor-gestion/src
RUN uv sync --all-packages --frozen --no-dev
COPY configs ./configs
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8090 8091
CMD ["uvicorn", "armor.service:app", "--host", "0.0.0.0", "--port", "8090"]
