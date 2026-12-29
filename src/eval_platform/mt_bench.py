"""Loads the answers in MT-Bench's public human judgments (CC-BY-4.0).

https://huggingface.co/datasets/lmsys/mt_bench_human_judgments
"""

import json
import random
from pathlib import Path
from typing import Any

import httpx2
from sqlalchemy import insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from eval_platform.datasets import import_dataset
from eval_platform.models import HumanLabel, Output, Run, Target, TestCase

DATASET = "mt_bench_human"
ROWS_URL = "https://datasets-server.huggingface.co/rows"
DOWNLOADED = Path("data/mt_bench_human_judgments.jsonl")

Pair = tuple[int, str, str]  # question id, then the two models in alphabetical order


def load_human_judgments(path: Path = DOWNLOADED) -> list[dict[str, Any]]:
    """Read the human judgments, downloading them the first time."""
    if not path.exists():
        rows: list[dict[str, Any]] = []
        with httpx2.Client(timeout=60) as http:
            total = 1
            while len(rows) < total:
                reply = http.get(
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
        path.parent.mkdir(exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return [json.loads(line) for line in path.open()]


def _pair(row: dict[str, Any]) -> Pair:
    first, second = sorted((row["model_a"], row["model_b"]))
    return row["question_id"], first, second


def sample_pairs(rows: list[dict[str, Any]]) -> list[Pair]:
    """Every first-turn pair, in an order that looks random but never changes."""
    pairs = sorted({_pair(row) for row in rows if row["turn"] == 1})
    random.Random(0).shuffle(pairs)
    return pairs


async def import_answers(
    session: AsyncSession, rows: list[dict[str, Any]]
) -> dict[tuple[int, str], int]:
    """Store each model's first-turn answers as a completed run.

    Returns the output id for each (question id, model). Importing again reuses what's
    there. The caller commits.
    """
    questions: dict[int, str] = {}
    answers: dict[str, dict[int, str]] = {}
    for row in rows:
        for side in ("a", "b"):
            question, answer = row[f"conversation_{side}"][:2]
            questions[row["question_id"]] = question["content"]
            by_question = answers.setdefault(row[f"model_{side}"], {})
            by_question[row["question_id"]] = answer["content"]

    version = await import_dataset(
        session,
        DATASET,
        [{"question_id": id, "question": questions[id]} for id in sorted(questions)],
    )
    cases = await session.execute(
        select(TestCase.id, TestCase.data).where(
            TestCase.dataset_version_id == version.version_id
        )
    )
    case_ids = {case.data["question_id"]: case.id for case in cases}

    output_ids = {}
    for model, by_question in sorted(answers.items()):
        name = f"{DATASET}/{model}"
        run_id = await session.scalar(
            select(Run.id)
            .join(Target)
            .where(Target.name == name, Run.dataset_version_id == version.version_id)
        )
        if run_id is None:
            target_id = await session.scalar(
                insert(Target)
                .values(name=name, model=model, prompt_template="{question}", params={})
                .returning(Target.id)
            )
            run_id = await session.scalar(
                insert(Run)
                .values(
                    dataset_version_id=version.version_id,
                    target_id=target_id,
                    status="completed",
                )
                .returning(Run.id)
            )
            await session.execute(
                insert(Output),
                [
                    {
                        "run_id": run_id,
                        "test_case_id": case_ids[question_id],
                        "text": text,
                        "latency_ms": 0,  # unknown
                    }
                    for question_id, text in sorted(by_question.items())
                ],
            )
        outputs = await session.execute(
            select(Output.id, TestCase.data)
            .join(TestCase)
            .where(Output.run_id == run_id)
        )
        for output in outputs:
            output_ids[output.data["question_id"], model] = output.id
    return output_ids


async def import_human_votes(
    session: AsyncSession,
    rows: list[dict[str, Any]],
    output_ids: dict[tuple[int, str], int],
) -> None:
    """Store the first-turn votes, with the lower output id first in every pair."""
    labels = []
    for row in rows:
        if row["turn"] != 1:
            continue
        a, b = (output_ids[row["question_id"], row[f"model_{side}"]] for side in "ab")
        a_won = {"model_a": 1.0, "model_b": 0.0, "tie": 0.5}[row["winner"]]
        labels.append(
            {
                "output_id": min(a, b),
                "compared_output_id": max(a, b),
                "rater": row["judge"],
                "criterion": "overall",
                "value": a_won if a < b else 1 - a_won,
            }
        )
    # One person voted twice on the same pair; the first vote counts.
    await session.execute(pg_insert(HumanLabel).on_conflict_do_nothing(), labels)
