import json
import re
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from eval_platform.scorers import (
    ScoringError,
    SkipCaseError,
    exact_match,
    get_scorer,
    json_schema,
    normalise,
    normalised_match,
    numeric,
    regex,
    scorer,
)

numbers = st.integers() | st.floats(allow_nan=False, allow_infinity=False)
json_values = st.recursive(
    st.none() | st.booleans() | numbers | st.text(),
    lambda inner: st.lists(inner) | st.dictionaries(st.text(), inner),
    max_leaves=10,
)


@given(st.text())
def test_normalising_twice_changes_nothing_more(text: str) -> None:
    assert normalise(normalise(text)) == normalise(text)


@given(st.text())
def test_perfect_text_scores_1(text: str) -> None:
    assert exact_match(text, expected=text).value == 1
    assert normalised_match(text, expected=text).value == 1
    assert regex(text, pattern=re.escape(text)).value == 1


@given(numbers)
def test_perfect_number_scores_1(number: float) -> None:
    assert numeric(f"The answer is {number}.", expected=str(number)).value == 1


@given(json_values)
def test_perfect_json_scores_1(value: Any) -> None:
    assert json_schema(json.dumps(value), schema={"const": value}).value == 1


@given(st.text(), st.text())
def test_exact_match_implies_normalised_match(output: str, expected: str) -> None:
    exact = exact_match(output, expected=expected).value
    assert exact <= normalised_match(output, expected=expected).value


@given(st.integers(-1000, 1000), st.integers(-1000, 1000), st.integers(0, 1000))
def test_numeric_tolerance(found: int, expected: int, tolerance: int) -> None:
    result = numeric(str(found), expected=str(expected), tolerance=tolerance)
    assert result.value == (abs(found - expected) <= tolerance)


@given(st.text())
def test_any_output_can_be_scored(text: str) -> None:
    results = [
        exact_match(text, expected="42"),
        normalised_match(text, expected="42"),
        regex(text, pattern="42"),
        json_schema(text, schema={"type": "object"}),
        numeric(text, expected="42"),
    ]
    assert all(result.value in (0, 1) for result in results)


@pytest.mark.parametrize(
    ("output", "expected", "score"),
    [
        ("  The Answer:   Paris! ", "the answer paris", 1),
        ("well-known", "well known", 1),
        ("London", "Paris", 0),
        ("3.14", "314", 0),
        ("-5", "5", 0),
        ("!", "?", 0),
        ("anything", "?", 0),
    ],
)
def test_normalised_match(output: str, expected: str, score: float) -> None:
    assert normalised_match(output, expected=expected).value == score


@pytest.mark.parametrize(
    ("output", "expected", "tolerance", "score"),
    [
        ("Total: 1,234.5 dollars", "1234.5", 0, 1),
        ("between 3-5", "5", 0, 1),
        ("It is -5", "5", 0, 0),
        ("3.1", "3.0", 0.1, 1),
        ("3.11", "3.0", 0.1, 0),
        ("1, 2, 3", "3", 0, 1),
        ("no idea", "3", 0, 0),
        ("1e5", "Area is 100000", 0, 1),
    ],
)
def test_numeric(output: str, expected: str, tolerance: float, score: float) -> None:
    assert numeric(output, expected=expected, tolerance=tolerance).value == score


def test_numeric_skips_when_nothing_to_compare_with() -> None:
    with pytest.raises(SkipCaseError):
        numeric("42", expected="unknown")


@pytest.mark.parametrize(
    ("output", "score"),
    [
        ('{"score": 3}', 1),
        ('{"score": "3"}', 0),
        ("{}", 0),
        ('{"score": NaN}', 0),
        ('Sure! {"score": 3}', 0),
        ("[" * 100_000, 0),
    ],
    ids=["valid", "wrong-type", "missing-key", "nan", "extra-text", "very-deep"],
)
def test_json_schema(output: str, score: float) -> None:
    schema = {
        "type": "object",
        "properties": {"score": {"type": "integer"}},
        "required": ["score"],
    }
    result = json_schema(output, schema=schema)
    assert result.value == score
    assert ("error" in result.details) == (score == 0)


def test_bad_settings_are_reported() -> None:
    with pytest.raises(ScoringError, match="invalid pattern"):
        regex("text", pattern="(")
    with pytest.raises(ScoringError, match="invalid JSON schema"):
        json_schema("{}", schema={"type": "nonsense"})
    with pytest.raises(ScoringError, match="can't follow a .ref"):
        json_schema("{}", schema={"$ref": "https://example.com/schema.json"})


def test_registry_rejects_unknown_and_duplicate_names() -> None:
    with pytest.raises(ScoringError, match="no scorer called 'nope'"):
        get_scorer("nope")
    with pytest.raises(ScoringError, match="already exists"):
        scorer("regex")(regex)
