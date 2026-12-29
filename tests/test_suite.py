import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
import yaml
from conftest import run_sql
from typer.testing import CliRunner, Result

from eval_platform import cli
from eval_platform.comparison import CaseAnswers, CaseScores, compare_scores
from eval_platform.datasets import read_jsonl
from eval_platform.gate import GateConfig, check_gate
from eval_platform.llm import GenerateParams, LLMError, Response
from eval_platform.report import code, to_markdown
from eval_platform.scorers import get_scorer
from eval_platform.suite import SuiteError, load_suite

DEMO = Path(__file__).parent.parent / "suites" / "demo" / "suite.yaml"
CASES = [
    {"q": str(number), "answer": str(number), "tags": ["critical"] * (number == 0)}
    for number in range(20)
]
SUITE = {
    "dataset": "cases.jsonl",
    "model": "echo",
    "prompt": "{q}",
    "scorer": "exact_match",
    "settings": {"expected": "{answer}"},
    "gate": {"max_drop": 0.02, "critical_tag": "critical"},
}


class Echo:
    """Replies with the prompt, so "{q}" is a good prompt and anything else is bad."""

    model = "echo"

    def __init__(self) -> None:
        self.calls = 0
        self.broken: set[str] = set()

    async def generate(self, prompt: str, params: GenerateParams) -> Response:
        self.calls += 1
        if prompt in self.broken:
            raise LLMError("out of memory", retryable=False)
        return Response(prompt, 1, 1, 1, "stop")


@pytest.fixture
def model(db: str, monkeypatch: pytest.MonkeyPatch) -> Echo:
    echo = Echo()

    @asynccontextmanager
    async def client(model: str) -> AsyncIterator[Echo]:
        yield echo

    monkeypatch.setattr(cli, "model_client", client)
    return echo


def write_suite(folder: Path, name: str = "suite.yaml", **changes: object) -> Path:
    lines = [json.dumps(case) + "\n" for case in CASES]
    (folder / "cases.jsonl").write_text("".join(lines))
    file = folder / name
    file.write_text(yaml.safe_dump({**SUITE, **changes}))
    return file


def evals(*args: object) -> Result:
    return CliRunner().invoke(cli.app, [str(arg) for arg in args])


def test_run_then_run_again_uses_the_cache(model: Echo, tmp_path: Path) -> None:
    suite = write_suite(tmp_path)

    first, second = evals("run", suite), evals("run", suite)

    # Only the id goes to stdout, so that a script can capture it.
    assert (first.stdout, second.stdout) == ("1\n", "2\n")
    assert "20 cases answered (20 from the cache)" in second.stderr
    assert model.calls == 20
    result = evals("compare", 1, 2, "--suite", suite)
    assert result.exit_code == 0
    assert "gate: passed" in result.stdout


def test_unfinished_run_is_resumed(model: Echo, tmp_path: Path, db: str) -> None:
    suite = write_suite(tmp_path)
    model.broken = {"3", "4"}

    failed = evals("run", suite)

    assert (failed.exit_code, failed.stdout) == (2, "")
    assert "run 1: 2 cases failed, e.g. out of memory" in failed.stderr
    # Scoring now would leave gaps that look like a finished run.
    assert run_sql(db, "SELECT count(*) FROM scores") == [(0,)]

    model.broken = set()
    finished = evals("run", suite)
    assert finished.stdout == "1\n"
    assert "18 already done" in finished.stderr
    assert run_sql(db, "SELECT count(*), avg(value) FROM scores") == [(20, 1.0)]


def test_worse_prompt_fails_the_gate(model: Echo, tmp_path: Path) -> None:
    good = write_suite(tmp_path)
    worse = write_suite(tmp_path, "worse.yaml", prompt="It is {q}.")
    evals("run", good)
    evals("run", worse)

    result = evals("compare", 1, 2, "--suite", good)

    assert result.exit_code == 1
    assert "gate: failed" in result.stdout
    assert "'critical' cases got worse: [1]" in result.stdout
    assert "Worse on 20 cases (worst 10 shown)" in result.stdout
    assert "| `0` | `It is 0.` |" in result.stdout


def test_compare_scores_both_runs_with_the_given_suite(
    model: Echo, tmp_path: Path
) -> None:
    # The new version also swaps in a scorer that accepts anything.
    good = write_suite(tmp_path)
    cheat = write_suite(
        tmp_path,
        "cheat.yaml",
        prompt="It is {q}.",
        scorer="regex",
        settings={"pattern": ""},
        gate={"max_drop": 1},
    )
    evals("run", good)
    evals("run", cheat)

    assert evals("compare", 2, 1, "--suite", good).exit_code == 0
    assert evals("compare", 1, 2, "--suite", good).exit_code == 1


def test_mistakes_exit_with_2(model: Echo, tmp_path: Path) -> None:
    suite = write_suite(tmp_path)
    evals("run", suite)

    unknown_run = evals("compare", 1, 99, "--suite", suite)
    assert (unknown_run.exit_code, unknown_run.stdout) == (2, "")
    assert "run 99 has no outputs" in unknown_run.stderr
    mistakes: list[tuple[dict[str, object], str]] = [
        ({"dataset": "gone.jsonl"}, "there is no dataset at"),
        ({"prompt": "{typo}"}, "can't fill in the prompt"),
        ({"scorer": "typo"}, "no scorer called 'typo'"),
        ({"gate": {}}, "max_drop"),
    ]
    for changes, message in mistakes:
        result = evals("run", write_suite(tmp_path, "bad.yaml", **changes))
        assert (result.exit_code, result.stdout) == (2, "")
        assert message in result.stderr


def test_wrong_suite_files_are_refused(tmp_path: Path) -> None:
    for text in ("", "model: [", "model: x\nextra: 1"):
        file = tmp_path / "suite.yaml"
        file.write_text(text)
        with pytest.raises(SuiteError, match=r"suite\.yaml"):
            load_suite(file)


def test_demo_suite_is_valid() -> None:
    suite = load_suite(DEMO)
    rows = read_jsonl(DEMO.parent / suite.dataset)

    get_scorer(suite.scorer)
    assert len(rows) == len({row["question"] for row in rows}) == 100
    assert all(row["answer"] and suite.prompt.format_map(row) for row in rows)
    assert sum(suite.gate.critical_tag in row.get("tags", []) for row in rows) == 10


def test_model_output_cannot_break_the_report() -> None:
    attack = "a`b | c\n@someone [x](http://evil) <img src=x>"

    shown = code(attack)

    assert shown == "`a'b ¦ c @someone [x](http://evil) <img src=x>`"
    assert code("x" * 500) == "`" + "x" * 119 + "…`"
    comparison = compare_scores([CaseScores(1, frozenset({attack}), 1.0, 0.0)])
    gate = check_gate(comparison, GateConfig(max_drop=0))
    report = to_markdown(comparison, gate, {1: CaseAnswers({"q": attack}, "", attack)})
    assert report.count(shown) == 2
    assert "(empty)" in report
    rows = [line for line in report.splitlines() if line.startswith("| 1 ")]
    assert [row.count("|") for row in rows] == [6]
