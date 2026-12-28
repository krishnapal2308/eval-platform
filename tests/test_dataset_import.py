import asyncio
import json
from pathlib import Path

import pytest
from conftest import run_sql
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from typer.testing import CliRunner

from eval_platform.cli import app
from eval_platform.datasets import ImportResult, import_dataset

SAMPLE = Path(__file__).parent / "data" / "mt_bench_sample.jsonl"
COUNTS = """
    SELECT (SELECT count(*) FROM datasets),
           (SELECT count(*) FROM dataset_versions),
           (SELECT count(*) FROM test_cases)
"""


def import_text(tmp_path: Path, content: str) -> str:
    file = tmp_path / "cases.jsonl"
    file.write_text(content, encoding="utf-8")
    result = CliRunner().invoke(app, ["dataset", "import", str(file)])
    assert result.exit_code == 0, result.output
    return result.output


def test_import_stores_every_row_in_order(db: str) -> None:
    result = CliRunner().invoke(app, ["dataset", "import", str(SAMPLE)])

    assert result.exit_code == 0, result.output
    assert "Created version 1 of 'mt_bench_sample': 8 cases" in result.output
    stored = run_sql(db, "SELECT data::text FROM test_cases ORDER BY position")
    expected = SAMPLE.read_text(encoding="utf-8").splitlines()
    assert [json.loads(str(row[0])) for row in stored] == [
        json.loads(line) for line in expected
    ]


def test_same_file_twice_reuses_the_version(db: str) -> None:
    for _ in range(2):
        result = CliRunner().invoke(app, ["dataset", "import", str(SAMPLE)])

    assert "Already imported as version 1" in result.output
    assert run_sql(db, COUNTS) == [(1, 1, 8)]


@pytest.mark.parametrize(
    ("second", "versions"),
    [
        ('{"b":2,   "a":1}\n\n{"a":3}', 1),
        ('{"a": 1, "b": 2}\n{"a": 4}\n', 2),
        ('{"a": 3}\n{"a": 1, "b": 2}\n', 2),
    ],
    ids=["key-order-and-spacing", "changed-row", "reordered-rows"],
)
def test_what_counts_as_new_content(
    db: str, tmp_path: Path, second: str, versions: int
) -> None:
    import_text(tmp_path, '{"a": 1, "b": 2}\n{"a": 3}\n')
    import_text(tmp_path, second)

    assert run_sql(db, COUNTS) == [(1, versions, 2 * versions)]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ('{"a": 1}\n{oops}\n', "line 2"),
        ('{"a": 1}\n[1]\n', "line 2: expected a JSON object"),
        ('{"a": NaN}\n', "line 1: NaN"),
        ("\n", "no rows"),
    ],
    ids=["invalid-json", "not-an-object", "nan", "empty"],
)
def test_bad_file_saves_nothing(
    db: str, tmp_path: Path, content: str, message: str
) -> None:
    file = tmp_path / "bad.jsonl"
    file.write_text(content)

    result = CliRunner().invoke(app, ["dataset", "import", str(file)])

    assert result.exit_code == 1
    assert message in result.output
    assert run_sql(db, COUNTS) == [(0, 0, 0)]


def test_simultaneous_imports_share_one_version(db: str) -> None:
    async def import_once() -> ImportResult:
        engine = create_async_engine(db)
        try:
            async with AsyncSession(engine) as session, session.begin():
                return await import_dataset(session, "d", [{"a": 1}])
        finally:
            await engine.dispose()

    async def import_many() -> list[ImportResult]:
        return await asyncio.gather(*(import_once() for _ in range(10)))

    results = asyncio.run(import_many())

    assert sum(result.created for result in results) == 1
    assert len({result.version_id for result in results}) == 1
    assert run_sql(db, COUNTS) == [(1, 1, 1)]
