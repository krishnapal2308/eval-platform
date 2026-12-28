"""Loads the answers in MT-Bench's public human judgments (CC-BY-4.0).

https://huggingface.co/datasets/lmsys/mt_bench_human_judgments
"""

from typing import Any

from sqlalchemy import insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from eval_platform.datasets import import_dataset
from eval_platform.models import Output, Run, Target, TestCase

DATASET = "mt_bench_human"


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
