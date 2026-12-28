"""Judge a sample of MT-Bench answers with a local model and print the results.

Needs Postgres, Ollama and the judge model. Safe to stop and start again.

    uv run python scripts/judge_mt_bench.py --pairs 200 --outputs 48
"""

import argparse
import asyncio
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

import httpx2
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from eval_platform.db import database_url
from eval_platform.judge import judge_outputs, judge_pairs, pairwise_stats
from eval_platform.models import Score
from eval_platform.mt_bench import import_answers
from eval_platform.ollama import OllamaClient
from eval_platform.runner import RunnerConfig

DATA = Path(__file__).parent.parent / "data" / "mt_bench_human_judgments.jsonl"
ROWS_URL = "https://datasets-server.huggingface.co/rows"


async def load_rows() -> list[dict[str, Any]]:
    """Read the human judgments, downloading them the first time."""
    if not DATA.exists():
        rows: list[dict[str, Any]] = []
        async with httpx2.AsyncClient(timeout=60) as http:
            total = 1
            while len(rows) < total:
                reply = await http.get(
                    ROWS_URL,
                    params={
                        "dataset": "lmsys/mt_bench_human_judgments",
                        "config": "default",
                        "split": "human",
                        "offset": len(rows),
                        "length": 100,
                    },
                )
                page = reply.raise_for_status().json()
                total = page["num_rows_total"]
                rows += [item["row"] for item in page["rows"]]
        DATA.parent.mkdir(exist_ok=True)
        DATA.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return [json.loads(line) for line in DATA.open()]


def percent(part: int, whole: int) -> str:
    return f"{part}/{whole} ({part / whole:.1%})" if whole else "none"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--outputs", type=int, default=48)
    parser.add_argument("--concurrency", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    config = RunnerConfig(concurrency=args.concurrency)

    rows = await load_rows()
    engine = create_async_engine(database_url())
    async with AsyncSession(engine) as session, session.begin():
        ids = await import_answers(session, rows)

    # A fixed seed, and a sample that only grows, so results can be repeated.
    pairs = sorted(
        {
            (row["question_id"], *sorted((row["model_a"], row["model_b"])))
            for row in rows
            if row["turn"] == 1
        }
    )
    random.Random(0).shuffle(pairs)
    outputs = sorted(ids)
    random.Random(0).shuffle(outputs)

    async with httpx2.AsyncClient(base_url="http://localhost:11434") as http:
        client = OllamaClient(http, args.model)
        start = time.monotonic()
        summary = await judge_pairs(
            engine,
            client,
            [(ids[q, a], ids[q, b]) for q, a, b in pairs[: args.pairs]],
            config,
        )
        print(f"pairwise: {summary}, {time.monotonic() - start:.0f}s")
        stats = await pairwise_stats(engine, summary.scorer_id)
        singles = stats.single_verdicts_with_winner
        print("pairs judged:          ", stats.pairs)
        print("disagreement on swap:  ", percent(stats.disagreements, stats.pairs))
        print("  complete reversals:  ", percent(stats.reversals, stats.pairs))
        print("first position wins:   ", percent(stats.first_position_wins, singles))
        print("decided, longer wins:  ", percent(stats.longer_wins, stats.decided))

        start = time.monotonic()
        summary = await judge_outputs(
            engine, client, [ids[key] for key in outputs[: args.outputs]], config
        )
        print(f"pointwise: {summary}, {time.monotonic() - start:.0f}s")
        async with engine.connect() as conn:
            values = list(
                await conn.scalars(
                    select(Score.value).where(Score.scorer_id == summary.scorer_id)
                )
            )
        scores = [round(value * 4) + 1 for value in values]
        print("scores 1 to 5:", {score: scores.count(score) for score in range(1, 6)})
    await engine.dispose()


asyncio.run(main())
