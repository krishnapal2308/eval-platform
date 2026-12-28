# Eval Platform

[![CI](https://github.com/krishnapal2308/eval-platform/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/krishnapal2308/eval-platform/actions/workflows/ci.yml)

A platform to run, score and compare LLM evaluations.

## Setup

Needs [uv](https://docs.astral.sh/uv/) and Docker.

```sh
uv sync
uv run pre-commit install      # run lint and type checks on every commit
docker compose up -d --wait    # API on :8000, Postgres on :5432, Redis on :6379
uv run alembic upgrade head    # create the tables
curl localhost:8000/health
uv run pytest
```

Tests against a real model need [Ollama](https://ollama.com) and `ollama pull llama3.2:1b`. Without them, those tests are skipped.

After changing code, rebuild the API container with `docker compose up -d --build --wait`.

## Import a dataset

```sh
uv run evals dataset import tests/data/mt_bench_sample.jsonl
```

The file holds one JSON object per line. Importing the same content again reuses the existing version.

## Attribution

`tests/data/mt_bench_sample.jsonl` holds 8 unmodified questions from MT-Bench, part of [FastChat](https://github.com/lm-sys/FastChat) (Apache License 2.0).
