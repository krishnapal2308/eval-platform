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

## Run a suite and compare two versions

A suite file such as [`suites/demo/suite.yaml`](suites/demo/suite.yaml) names the dataset, model, prompt, scorer and gate.

```sh
ollama pull llama3.2:1b
uv run evals run suites/demo/suite.yaml    # prints the run's id
uv run evals compare 1 2 --suite suites/demo/suite.yaml
```

`compare` matches the runs case by case and gives the mean change with a 95% bootstrap interval. It exits with 1 if the gate fails:

- the mean drops past `max_drop` and the whole interval is below 0,
- any case tagged `critical_tag` scores lower, or
- a case has a score in only one of the runs.

An interrupted run carries on where it stopped when you run the suite again.

The run list, comparisons and judge calibration are at <http://localhost:8000>, and the read-only API is at <http://localhost:8000/docs>.

On each pull request, [`eval.yml`](.github/workflows/eval.yml) runs the demo suite with the prompt from `main` and the new one, comments the comparison, and fails if the gate fails.

## Judge answers with a local model

```sh
ollama pull qwen2.5:7b
uv run python scripts/judge_mt_bench.py --pairs 200 --outputs 48
```

Compares pairs of MT-Bench answers in both orders and reports how often the verdict changes. Takes about 30 minutes on an Apple M5, and can be stopped and restarted.

## Check the judge against people

```sh
uv run python scripts/calibrate_judge.py --split test --prompts v1 v2
```

Compares two judge prompts with MT-Bench's human votes on 300 pairs that were not used to write either prompt. It took about 100 minutes of judging on an Apple M5.

| Measure (95% interval) | v1 | v2, with reference notes |
| --- | --- | --- |
| Agreement with the majority vote | 66.0% (60.5 to 71.2) | 63.4% (55.8 to 70.8) |
| Cohen's kappa | 0.49 (0.41 to 0.56) | 0.45 (0.34 to 0.56) |
| Agreement when both picked a winner | 89.7% (83.6 to 94.7) | 87.6% (80.4 to 93.5) |

v2 showed no gain, so v1 is the default.

## Attribution

The demo questions in `suites/demo` were written for this project.

`tests/data/mt_bench_sample.jsonl` holds 8 unmodified questions from MT-Bench, part of [FastChat](https://github.com/lm-sys/FastChat) (Apache License 2.0).

The judging scripts download [MT-Bench human judgments](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) by LMSYS (CC-BY-4.0). They are not stored in this repo.
