"""Compare judge prompts with the human votes in MT-Bench.

"dev" is for improving a prompt. "test" is for comparing finished prompts: don't
change a prompt because of what it shows. Safe to stop and start again.

    uv run python scripts/calibrate_judge.py --split test --prompts v1 v2
"""

import argparse
import asyncio
import json
import logging
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx2
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from eval_platform.calibration import (
    CalibrationPair,
    Verdicts,
    agreement,
    clear_wins,
    cohen_kappa,
    human_verdicts,
    load_pairs,
    question_interval,
)
from eval_platform.db import database_url
from eval_platform.judge import PAIRWISE_V1, PAIRWISE_V2, judge_pairs, pairwise_stats
from eval_platform.mt_bench import (
    import_answers,
    import_human_votes,
    load_human_judgments,
    sample_pairs,
)
from eval_platform.ollama import OllamaClient
from eval_platform.runner import RunnerConfig

PROMPTS = {prompt.version: prompt for prompt in (PAIRWISE_V1, PAIRWISE_V2)}
SPLITS = {"dev": slice(0, 200), "test": slice(200, 500)}

Statistic = Callable[[list[CalibrationPair]], float]
Raters = Callable[[list[CalibrationPair]], Verdicts]


def with_judge(measure: Callable[[Verdicts], float], scorer_id: int) -> Statistic:
    def statistic(pairs: list[CalibrationPair]) -> float:
        return measure(
            [(pair.judged[scorer_id], pair.human) for pair in pairs if pair.human]
        )

    return statistic


MEASURES: dict[str, Callable[[Verdicts], float]] = {
    "agreement": agreement,
    "kappa": cohen_kappa,
    "agreement, clear wins": lambda verdicts: agreement(clear_wins(verdicts)),
    "kappa, clear wins": lambda verdicts: cohen_kappa(clear_wins(verdicts)),
}


def show(name: str, pairs: list[CalibrationPair], statistic: Statistic) -> None:
    low, high = question_interval(pairs, statistic)
    print(f"  {name:<24}{statistic(pairs):7.3f}   [{low:.3f}, {high:.3f}]")


def table(
    title: str, pairs: list[CalibrationPair], columns: dict[str, Raters]
) -> dict[str, Any]:
    """One table of the saved report. A column turns pairs into two raters' verdicts."""

    def cell(measure: Callable[[Verdicts], float], raters: Raters) -> list[float]:
        def statistic(sample: list[CalibrationPair]) -> float:
            return measure(raters(sample))

        return [statistic(pairs), *question_interval(pairs, statistic)]

    return {
        "title": title,
        "columns": list(columns),
        "rows": [
            {"measure": name, "values": [cell(measure, v) for v in columns.values()]}
            for name, measure in MEASURES.items()
        ],
    }


def longer_wins(verdicts: Iterable[tuple[str | None, int]]) -> str:
    decided = [(v, by) for v, by in verdicts if v in ("a", "b") and by != 0]
    longer = sum((v == "a") == (by > 0) for v, by in decided)
    return f"{longer}/{len(decided)} ({longer / len(decided):.1%})"


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--prompts", choices=PROMPTS, nargs="+", required=True)
    parser.add_argument("--save", type=Path, help="also save the tables as JSON")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    rows = load_human_judgments()
    engine = create_async_engine(database_url())
    async with AsyncSession(engine) as session, session.begin():
        ids = await import_answers(session, rows)
        await import_human_votes(session, rows, ids)
    chosen = sample_pairs(rows)[SPLITS[args.split]]
    output_pairs = [(ids[q, a], ids[q, b]) for q, a, b in chosen]

    scorer_ids = {}
    async with httpx2.AsyncClient(base_url="http://localhost:11434") as http:
        client = OllamaClient(http, args.model)
        for version in args.prompts:
            start = time.monotonic()
            summary = await judge_pairs(
                engine,
                client,
                output_pairs,
                RunnerConfig(concurrency=2),
                PROMPTS[version],
            )
            scorer_ids[version] = summary.scorer_id
            print(f"{version}: {summary}, {time.monotonic() - start:.0f}s")

    wanted = {(min(pair), max(pair)) for pair in output_pairs}
    voted = await load_pairs(engine, list(scorer_ids.values()), wanted)
    pairs = [pair for pair in voted if pair.human]
    print(f"\n{args.split}: {len(wanted)} pairs, {len(voted)} judged by every prompt,")
    print(f"{len(pairs)} of those with a majority human vote\n")
    for version, scorer_id in scorer_ids.items():
        print(version)
        for name, measure in MEASURES.items():
            show(name, pairs, with_judge(measure, scorer_id))
        verdicts = [(pair.judged[scorer_id], pair.human or "") for pair in pairs]
        print("  clear wins on both sides:", len(clear_wins(verdicts)))
        print("  judge ties:", sum(verdict == "tie" for verdict, _ in verdicts))
        judge_lengths = [(p.judged[scorer_id], p.a_longer_by) for p in pairs]
        print("  longer answer wins:", longer_wins(judge_lengths))
        print("  all pairs so far:", await pairwise_stats(engine, scorer_id))
    print("people")
    for name, measure in MEASURES.items():
        show(name, voted, lambda sample, m=measure: m(human_verdicts(sample)))  # type: ignore[misc]
    print("  longer answer wins:", longer_wins((p.human, p.a_longer_by) for p in pairs))

    if len(scorer_ids) == 2:
        old, new = scorer_ids
        print(f"{new} minus {old}, on the same pairs")
        for name, measure in list(MEASURES.items())[:2]:
            before = with_judge(measure, scorer_ids[old])
            after = with_judge(measure, scorer_ids[new])
            show(name, pairs, lambda s, a=after, b=before: a(s) - b(s))  # type: ignore[misc]
    await engine.dispose()

    if args.save:

        def against_majority(scorer_id: int) -> Raters:
            return lambda sample: [
                (pair.judged[scorer_id], pair.human) for pair in sample if pair.human
            ]

        def against_each_vote(scorer_id: int) -> Raters:
            return lambda sample: [
                (pair.judged[scorer_id], vote) for pair in sample for vote in pair.votes
            ]

        report = {
            "date": datetime.now(UTC).date().isoformat(),
            "model": args.model,
            "pairs": len(voted),
            "tables": [
                table(
                    f"Against the majority vote ({len(pairs)} pairs have one)",
                    pairs,
                    {f"Prompt {v}": against_majority(i) for v, i in scorer_ids.items()},
                ),
                table(
                    "Against each single vote, next to two people",
                    voted,
                    {f"Prompt {v}": against_each_vote(i) for v, i in scorer_ids.items()}
                    | {"Two people": human_verdicts},
                ),
            ],
        }
        args.save.write_text(json.dumps(report, indent=2) + "\n", "utf-8")  # noqa: ASYNC240


asyncio.run(main())
