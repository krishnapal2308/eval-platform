from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncEngine
from test_gate import ROWS, add_run

from eval_platform.main import app
from eval_platform.models import Output


@pytest.fixture
def client(db: str) -> Iterator[TestClient]:
    with TestClient(app) as client:
        yield client


@pytest.fixture
async def two_runs(engine: AsyncEngine) -> tuple[int, int]:
    old = await add_run(engine, ROWS, [1.0, 0.5, 0.0, 1.0])
    return old, await add_run(engine, ROWS, [0.0, 1.0, 0.0, None])


def test_empty_database(client: TestClient) -> None:
    assert client.get("/api/datasets").json() == []
    assert client.get("/api/runs").json() == []
    assert "No runs yet" in client.get("/").text


@pytest.mark.anyio
async def test_datasets_and_runs(two_runs: tuple[int, int], client: TestClient) -> None:
    [dataset] = client.get("/api/datasets").json()
    assert (dataset["dataset"], dataset["cases"]) == ("d", 4)

    new, old = client.get("/api/runs").json()
    assert (new["id"], old["id"]) == (2, 1)
    assert (new["outputs"], old["outputs"]) == (3, 4)
    assert old["scores"] == [
        {"scorer_id": 1, "scorer": "s", "scored": 4, "mean": 0.625},
        {"scorer_id": 2, "scorer": "other", "scored": 4, "mean": 9.0},
    ]
    assert [run["id"] for run in client.get("/api/runs?limit=1").json()] == [2]
    assert [run["id"] for run in client.get("/api/runs?before=2").json()] == [1]


@pytest.mark.anyio
async def test_comparison(two_runs: tuple[int, int], client: TestClient) -> None:
    query = "baseline=1&candidate=2&scorer=1"

    result = client.get(f"/api/comparisons?{query}").json()
    assert result["overall"]["cases"] == 3
    assert result["by_tag"]["critical"]["mean"] == -1
    assert [case["case_number"] for case in result["regressions"]] == [1]
    assert result["only_before"] == [4]

    page = client.get(f"/compare?{query}").text
    assert "Cases that got worse (1)" in page
    assert "No score in the new run for cases 4." in page


@pytest.mark.anyio
@pytest.mark.parametrize("path", ["/api/comparisons", "/compare"])
async def test_comparison_mistakes(
    two_runs: tuple[int, int], client: TestClient, path: str
) -> None:
    missing = client.get(f"{path}?baseline=1&candidate=99&scorer=1")
    assert missing.status_code == 400
    assert "run 99 doesn" in missing.text
    for bad in ("0", "x", "9223372036854775808"):  # the last is too big for Postgres
        query = f"baseline=1&candidate={bad}&scorer=1"
        assert client.get(f"{path}?{query}").status_code == 422


@pytest.mark.anyio
async def test_pages_escape_model_output(
    two_runs: tuple[int, int], client: TestClient, engine: AsyncEngine
) -> None:
    async with engine.begin() as conn:
        await conn.execute(update(Output).values(text="<script>alert(1)</script>"))

    page = client.get("/compare?baseline=1&candidate=2&scorer=1").text

    assert "<script>" not in page
    assert page.count("&lt;script&gt;") == 2


def test_calibration_page(client: TestClient) -> None:
    page = client.get("/calibration")

    assert page.status_code == 200
    assert "qwen2.5:7b" in page.text
    assert "Two people" in page.text
