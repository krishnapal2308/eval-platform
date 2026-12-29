import asyncio
import json
import re
from typing import Any

import pytest
from conftest import run_query
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from eval_platform.fake_llm import FakeLLM
from eval_platform.judge import (
    PAIRWISE_SCHEMA,
    PAIRWISE_V2,
    JudgeError,
    JudgePrompt,
    PairwiseStats,
    judge_outputs,
    judge_pairs,
    model_family,
    pairwise_stats,
)
from eval_platform.llm import GenerateParams, Response
from eval_platform.mt_bench import import_answers
from eval_platform.runner import RunnerConfig

pytestmark = pytest.mark.anyio

FAST = RunnerConfig(calls_per_second=100_000, burst=1000)
Outputs = dict[tuple[int, str], int]


def human_row(question_id: int, a: str, b: str) -> dict[str, Any]:
    """A row shaped like MT-Bench's human judgments."""
    question = {"role": "user", "content": f"question {question_id}"}
    return {
        "question_id": question_id,
        "model_a": "alpaca-13b",
        "model_b": "gpt-4",
        "conversation_a": [question, {"role": "assistant", "content": a}],
        "conversation_b": [question, {"role": "assistant", "content": b}],
    }


@pytest.fixture
async def outputs(engine: AsyncEngine) -> Outputs:
    """Two models' answers to 10 questions. gpt-4's are longer in the first 7."""
    rows = [
        human_row(id, "short", "much longer")
        if id < 7
        else human_row(id, "much longer", "short")
        for id in range(10)
    ]
    async with AsyncSession(engine) as session, session.begin():
        return await import_answers(session, rows)


def all_pairs(outputs: Outputs) -> list[tuple[int, int]]:
    return [(outputs[id, "gpt-4"], outputs[id, "alpaca-13b"]) for id in range(10)]


class ScriptedJudge:
    """Reads the two answers from the prompt and applies a simple rule."""

    model = "qwen-fake"

    def __init__(self, rule: str) -> None:
        self.rule = rule
        self.prompts: list[str] = []

    async def generate(self, prompt: str, params: GenerateParams) -> Response:
        self.prompts.append(prompt)
        a, b = re.findall(r"\[Answer [AB]\]\n(.*?)\n\[End", prompt, re.DOTALL)
        verdict = {
            "first": "A",
            "second": "B",
            "longer": "A" if len(a) > len(b) else "B",
            "tie": "tie",
            "first or tie": "A" if len(a) > len(b) else "tie",
            "invalid": "C",
        }.get(self.rule, "A")
        text = json.dumps({"rationale": "because", "verdict": verdict})
        if self.rule == "not json":
            text = "I prefer A"
        stop_reason = "length" if self.rule == "cut off" else "stop"
        return Response(text, 1, 1, 1, stop_reason)


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        # Always picking a position flips every time and settles nothing.
        ("first", PairwiseStats(10, 10, 10, 20, 20, 0, 0)),
        ("second", PairwiseStats(10, 10, 10, 0, 20, 0, 0)),
        # Judging the text itself never flips.
        ("longer", PairwiseStats(10, 0, 0, 10, 20, 10, 10)),
        ("tie", PairwiseStats(10, 0, 0, 0, 0, 0, 0)),
        # A win one way and a tie the other is a disagreement but not a reversal.
        ("first or tie", PairwiseStats(10, 10, 0, 10, 10, 0, 0)),
    ],
)
async def test_bias_is_measured(
    engine: AsyncEngine, outputs: Outputs, rule: str, expected: PairwiseStats
) -> None:
    judge = ScriptedJudge(rule)

    summary = await judge_pairs(engine, judge, all_pairs(outputs), FAST)

    assert (summary.judged, summary.failures) == (10, [])
    assert len(judge.prompts) == 20
    assert await pairwise_stats(engine, summary.scorer_id) == expected


async def test_verdict_names_the_right_output(
    engine: AsyncEngine, outputs: Outputs
) -> None:
    await judge_pairs(engine, ScriptedJudge("longer"), all_pairs(outputs), FAST)

    winners = await run_query(
        engine,
        "SELECT o.text, count(*) FROM pairwise_judgments j JOIN outputs o"
        " ON o.id = CASE j.verdict WHEN 'a' THEN output_a_id ELSE output_b_id END"
        " GROUP BY 1",
    )
    assert winners == [("much longer", 10)]


async def test_prompt_contains_question_and_both_orders(
    engine: AsyncEngine, outputs: Outputs
) -> None:
    judge = ScriptedJudge("tie")

    await judge_pairs(engine, judge, all_pairs(outputs)[:1], FAST)

    first, swapped = judge.prompts
    assert "question 0" in first and "question 0" in swapped
    assert first.index("short") < first.index("much longer")
    assert swapped.index("much longer") < swapped.index("short")


async def test_judging_again_makes_no_calls(
    engine: AsyncEngine, outputs: Outputs
) -> None:
    pairs = all_pairs(outputs)
    await judge_pairs(engine, ScriptedJudge("longer"), pairs[:4], FAST)
    judge = ScriptedJudge("longer")

    # Giving a pair the other way round is still the same pair.
    summary = await judge_pairs(engine, judge, [(b, a) for a, b in pairs], FAST)

    assert (summary.skipped, summary.judged) == (4, 6)
    assert len(judge.prompts) == 12


async def test_new_prompt_is_judged_separately(
    engine: AsyncEngine, outputs: Outputs
) -> None:
    pairs = all_pairs(outputs)
    old = await judge_pairs(engine, ScriptedJudge("longer"), pairs, FAST)
    prompt = JudgePrompt(
        "v2",
        "{question}\n[Answer A]\n{answer_a}\n[End]\n[Answer B]\n{answer_b}\n[End]",
        PAIRWISE_SCHEMA,
    )
    new = await judge_pairs(engine, ScriptedJudge("longer"), pairs, FAST, prompt)

    assert (new.skipped, new.judged) == (0, 10)
    assert new.scorer_id != old.scorer_id
    assert await run_query(
        engine,
        "SELECT left(version, 3), config->>'model' FROM scorers ORDER BY id",
    ) == [("v1-", "qwen-fake"), ("v2-", "qwen-fake")]


@pytest.mark.parametrize(
    ("rule", "message"),
    [("cut off", "cut off"), ("not json", "unusable"), ("invalid", "unusable")],
)
async def test_bad_replies_are_failures_not_verdicts(
    engine: AsyncEngine, outputs: Outputs, rule: str, message: str
) -> None:
    summary = await judge_pairs(engine, ScriptedJudge(rule), all_pairs(outputs), FAST)

    assert summary.judged == 0
    assert len(summary.failures) == 10
    assert message in summary.failures[0]
    assert await run_query(engine, "SELECT count(*) FROM pairwise_judgments") == [(0,)]


async def test_pointwise_scores_are_saved_from_0_to_1(
    engine: AsyncEngine, outputs: Outputs
) -> None:
    ids = list(outputs.values())

    summary = await judge_outputs(engine, FakeLLM("qwen-fake"), ids, FAST)
    again = await judge_outputs(engine, FakeLLM("qwen-fake"), ids, FAST)

    assert (summary.judged, summary.failures) == (20, [])
    assert (again.judged, again.skipped) == (0, 20)
    rows = await run_query(engine, "SELECT value, (details->>'score')::int FROM scores")
    assert len({score for _, score in rows}) > 1
    assert all(value == (int(str(score)) - 1) / 4 for value, score in rows)


async def test_refuses_unfair_or_impossible_comparisons(
    engine: AsyncEngine, outputs: Outputs
) -> None:
    gpt4 = outputs[0, "gpt-4"]
    with pytest.raises(JudgeError, match="can't judge gpt-4"):
        await judge_outputs(engine, FakeLLM("gpt-3.5-turbo"), [gpt4], FAST)
    with pytest.raises(JudgeError, match="different test cases"):
        other_question = (gpt4, outputs[1, "alpaca-13b"])
        await judge_pairs(engine, ScriptedJudge("tie"), [other_question], FAST)
    with pytest.raises(JudgeError, match="no such outputs: \\[999\\]"):
        await judge_pairs(engine, ScriptedJudge("tie"), [(gpt4, 999)], FAST)


def test_model_family() -> None:
    assert model_family("llama3.2:1b") == model_family("Llama-13b") == "llama"
    assert model_family("qwen2.5:7b") != model_family("llama3.2:1b")


async def test_importing_answers_twice_reuses_them(
    engine: AsyncEngine, outputs: Outputs
) -> None:
    rows = [human_row(id, "short", "much longer") for id in range(10)]
    async with AsyncSession(engine) as session, session.begin():
        assert await import_answers(session, rows) == outputs
    assert await run_query(engine, "SELECT count(*) FROM outputs") == [(20,)]


async def test_two_judging_sessions_at_once_save_no_duplicates(
    engine: AsyncEngine, outputs: Outputs
) -> None:
    pairs = all_pairs(outputs)
    await asyncio.gather(
        *(judge_pairs(engine, ScriptedJudge("longer"), pairs, FAST) for _ in range(2))
    )
    assert await run_query(engine, "SELECT count(*) FROM pairwise_judgments") == [(10,)]


async def test_reference_is_written_without_seeing_the_answers(
    engine: AsyncEngine, outputs: Outputs
) -> None:
    class ReferenceJudge(ScriptedJudge):
        async def generate(self, prompt: str, params: GenerateParams) -> Response:
            if params.json_schema is None:
                self.prompts.append(prompt)
                return Response("the notes", 1, 1, 1, "stop")
            return await super().generate(prompt, params)

    judge = ReferenceJudge("tie")

    await judge_pairs(engine, judge, all_pairs(outputs)[:1], FAST, PAIRWISE_V2)

    reference, first, swapped = judge.prompts
    assert "question 0" in reference
    assert "short" not in reference.split("[Question]")[1]
    assert "much longer" not in reference
    assert "the notes" in first and "the notes" in swapped
