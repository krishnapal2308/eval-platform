FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.25 /uv /bin/

# Compile .pyc files at build time, and use the image's Python, not a downloaded one.
ENV UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=0
WORKDIR /app

# Dependencies change rarely, so they get their own cached layer.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

COPY src ./src
RUN uv sync --locked --no-dev --no-editable --no-cache

USER nobody
# 0.0.0.0 accepts connections from outside the container; 127.0.0.1 would not.
CMD [".venv/bin/uvicorn", "eval_platform.main:app", "--host", "0.0.0.0", "--port", "8000"]
