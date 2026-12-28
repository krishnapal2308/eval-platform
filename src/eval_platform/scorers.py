import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from jsonschema.exceptions import SchemaError, best_match
from jsonschema.validators import validator_for
from referencing import Registry
from referencing.exceptions import Unresolvable


class ScoringError(Exception):
    """The scorer or its settings are wrong, so nothing can be scored."""


class SkipCaseError(Exception):
    """This test case can't be scored, through no fault of the output."""


@dataclass(frozen=True)
class ScoreResult:
    value: float  # from 0 (worst) to 1 (best)
    details: dict[str, Any] = field(default_factory=dict)


# Takes the output text, then the scorer's settings as keyword arguments.
ScoreFunction = Callable[..., ScoreResult]


@dataclass(frozen=True)
class RegisteredScorer:
    name: str
    version: int
    score: ScoreFunction


SCORERS: dict[str, RegisteredScorer] = {}


def scorer(name: str, version: int = 1) -> Callable[[ScoreFunction], ScoreFunction]:
    """Register a function as a scorer.

    Raise the version when a change to the function can change its scores. A setting
    called `expected` is filled in from each test case; see score_run.
    """

    def register(function: ScoreFunction) -> ScoreFunction:
        if name in SCORERS:
            raise ScoringError(f"a scorer called '{name}' already exists")
        SCORERS[name] = RegisteredScorer(name, version, function)
        return function

    return register


def get_scorer(name: str) -> RegisteredScorer:
    if name not in SCORERS:
        raise ScoringError(f"no scorer called '{name}'; have {sorted(SCORERS)}")
    return SCORERS[name]


@scorer("exact_match")
def exact_match(output: str, *, expected: str) -> ScoreResult:
    return ScoreResult(float(output == expected))


def normalise(text: str) -> str:
    """Ignore case, punctuation and extra spaces, but keep 3.14 and -5 intact."""
    text = text.casefold()
    kept = []
    for index, char in enumerate(text):
        in_number = char in ".-" and text[index + 1 : index + 2].isdigit()
        is_punctuation = unicodedata.category(char).startswith("P")
        kept.append(" " if is_punctuation and not in_number else char)
    return " ".join("".join(kept).split())


@scorer("normalised_match")
def normalised_match(output: str, *, expected: str) -> ScoreResult:
    if not normalise(expected):  # only punctuation, so there's nothing to ignore
        return ScoreResult(float(output.strip() == expected.strip()))
    return ScoreResult(float(normalise(output) == normalise(expected)))


@scorer("regex")
def regex(output: str, *, pattern: str) -> ScoreResult:
    """Look for the pattern anywhere in the output."""
    try:
        match = re.search(pattern, output)
    except re.error as error:
        raise ScoringError(f"invalid pattern: {error}") from error
    return ScoreResult(float(match is not None), {"match": match and match[0]})


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


@scorer("json_schema")
def json_schema(output: str, *, schema: dict[str, Any]) -> ScoreResult:
    """Check that the whole output is JSON that fits the schema."""
    validator_class = validator_for(schema)
    try:
        validator_class.check_schema(schema)
    except SchemaError as error:
        raise ScoringError(f"invalid JSON schema: {error.message}") from error
    try:
        value = json.loads(output, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as error:
        return ScoreResult(0, {"error": f"not JSON: {error}"})
    # An empty registry stops the schema from fetching $ref links over the network.
    validator = validator_class(schema, registry=Registry())
    try:
        problem = best_match(validator.iter_errors(value))
    except Unresolvable as error:
        raise ScoringError(f"can't follow a $ref in the schema: {error}") from error
    if problem is None:
        return ScoreResult(1)
    return ScoreResult(0, {"error": problem.message[:500]})


NUMBER = re.compile(
    r"(?:(?<!\w)-)?"  # a minus sign, unless it's a range such as 3-5
    r"(?:[0-9]{1,3}(?:,[0-9]{3})+(?![0-9])|[0-9]+)"  # 1,000 or 1000
    r"(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,3})?"
)


def last_number(text: str) -> Decimal | None:
    numbers = NUMBER.findall(text)
    return Decimal(numbers[-1].replace(",", "")) if numbers else None


@scorer("numeric")
def numeric(output: str, *, expected: str, tolerance: float = 0) -> ScoreResult:
    """Compare the last numbers in the output and in the expected answer."""
    wanted = last_number(expected)
    if wanted is None:
        raise SkipCaseError(f"no number in the expected answer: {expected[:100]}")
    found = last_number(output)
    details = {"found": None if found is None else str(found), "expected": str(wanted)}
    # Decimal, because as floats 3.1 - 3.0 is slightly more than 0.1.
    close = found is not None and abs(found - wanted) <= Decimal(str(tolerance))
    return ScoreResult(float(close), details)
