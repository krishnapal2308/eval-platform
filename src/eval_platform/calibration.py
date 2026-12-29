"""How well a pairwise judge agrees with people."""

import math
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.orm import aliased

from eval_platform.models import HumanLabel, Output, PairwiseJudgment

# Verdicts are "a", "b" or "tie".
Verdicts = list[tuple[str, str]]  # two raters' verdicts on each pair
FLIP = {"a": "b", "b": "a", "tie": "tie"}


@dataclass(frozen=True)
class CalibrationPair:
    case_id: int
    votes: tuple[str, ...]  # one per person
    judged: dict[int, str]  # scorer id -> verdict
    a_longer_by: int

    @property
    def human(self) -> str | None:
        return majority(self.votes)


def majority(votes: Sequence[str]) -> str | None:
    """The most common vote, or None if the top two are equally common."""
    top = Counter(votes).most_common(2)
    if len(top) == 2 and top[0][1] == top[1][1]:
        return None
    return top[0][0]


def agreement(verdicts: Verdicts) -> float:
    """The share of pairs where both raters gave the same verdict."""
    if not verdicts:
        return math.nan
    return sum(x == y for x, y in verdicts) / len(verdicts)


def cohen_kappa(verdicts: Verdicts) -> float:
    """Agreement corrected for chance: 0 is what luck would give, 1 is perfect.

    Which answer is called "a" is arbitrary but changes how often each rater says "a",
    and so the agreement expected by chance. Counting every pair both ways round
    removes that.
    """
    both_ways = verdicts + [(FLIP[x], FLIP[y]) for x, y in verdicts]
    if not both_ways:
        return math.nan
    first = Counter(x for x, _ in both_ways)
    second = Counter(y for _, y in both_ways)
    expected = sum(first[label] * second[label] for label in FLIP) / len(both_ways) ** 2
    if expected == 1:  # both raters only ever said "tie"
        return math.nan
    return (agreement(both_ways) - expected) / (1 - expected)


def clear_wins(verdicts: Verdicts) -> Verdicts:
    return [pair for pair in verdicts if "tie" not in pair]


def human_verdicts(pairs: list[CalibrationPair]) -> Verdicts:
    """Every two people who voted on the same pair, as a benchmark for the judge."""
    return [two for pair in pairs for two in combinations(pair.votes, 2)]


def bootstrap_interval(
    pairs: list[CalibrationPair],
    statistic: Callable[[list[CalibrationPair]], float],
    resamples: int = 1000,
) -> tuple[float, float]:
    """A 95% interval, from recomputing the statistic on resampled data.

    Whole questions are resampled, not single pairs: pairs about the same question
    share answers, so treating them as independent would make the interval too narrow.
    """
    by_case = defaultdict(list)
    for pair in pairs:
        by_case[pair.case_id].append(pair)
    groups = list(by_case.values())
    rng = random.Random(0)
    values = []
    for _ in range(resamples):
        sample = [
            pair for group in rng.choices(groups, k=len(groups)) for pair in group
        ]
        value = statistic(sample)
        if not math.isnan(value):
            values.append(value)
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


async def load_pairs(
    engine: AsyncEngine, scorer_ids: list[int], pairs: set[tuple[int, int]]
) -> list[CalibrationPair]:
    """The given output pairs that every judge has judged and people have voted on."""
    a, b = aliased(Output), aliased(Output)
    async with engine.connect() as conn:
        judgments = await conn.execute(
            select(
                PairwiseJudgment.scorer_id,
                PairwiseJudgment.output_a_id,
                PairwiseJudgment.output_b_id,
                PairwiseJudgment.verdict,
                a.test_case_id,
                (func.length(a.text) - func.length(b.text)).label("a_longer_by"),
            )
            .join(a, PairwiseJudgment.output_a_id == a.id)
            .join(b, PairwiseJudgment.output_b_id == b.id)
            .where(PairwiseJudgment.scorer_id.in_(scorer_ids))
        )
        judged: dict[tuple[int, int], dict[int, str]] = defaultdict(dict)
        facts = {}
        for row in judgments:
            pair = (row.output_a_id, row.output_b_id)
            judged[pair][row.scorer_id] = row.verdict
            facts[pair] = (row.test_case_id, row.a_longer_by)
        labels = await conn.execute(
            select(
                HumanLabel.output_id, HumanLabel.compared_output_id, HumanLabel.value
            )
            .where(HumanLabel.compared_output_id.is_not(None))
            .order_by(HumanLabel.id)
        )
        votes = defaultdict(list)
        for label in labels:
            vote = {1.0: "a", 0.0: "b", 0.5: "tie"}[label.value]
            votes[label.output_id, label.compared_output_id].append(vote)
    return [
        CalibrationPair(case_id, tuple(votes[pair]), judged[pair], a_longer_by)
        for pair, (case_id, a_longer_by) in sorted(facts.items())
        if pair in pairs and votes[pair] and len(judged[pair]) == len(scorer_ids)
    ]
