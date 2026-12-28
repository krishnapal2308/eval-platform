# Eval Platform

[![CI](https://github.com/krishnapal2308/eval-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/krishnapal2308/eval-platform/actions/workflows/ci.yml)

A platform to run, score and compare LLM evaluations.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Docker.

```sh
uv sync
uv run pre-commit install      # run lint and type checks on every commit
docker compose up -d --wait    # API on :8000, Postgres on :5432, Redis on :6379
curl localhost:8000/health
uv run pytest
```

After changing code, rebuild the API container with `docker compose up -d --build --wait`.
