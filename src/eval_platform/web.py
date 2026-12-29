"""The read-only API under /api, and the pages."""

import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.ext.asyncio import AsyncEngine

from eval_platform.comparison import (
    Comparison,
    ComparisonError,
    compare_runs,
    load_answers,
)
from eval_platform.queries import (
    DatasetVersionInfo,
    RunInfo,
    list_datasets,
    list_runs,
)
from eval_platform.report import case_text

HERE = Path(__file__).parent
PAGE_SIZE = 50

router = APIRouter()
templates = Jinja2Templates(directory=HERE / "templates")
templates.env.globals["case_text"] = case_text


def get_engine(request: Request) -> AsyncEngine:
    engine: AsyncEngine = request.app.state.engine
    return engine


Engine = Annotated[AsyncEngine, Depends(get_engine)]
Id = Annotated[int, Query(ge=1, le=2**63 - 1)]  # what fits in a BIGINT column


@router.get("/api/datasets")
async def datasets(engine: Engine) -> list[DatasetVersionInfo]:
    return await list_datasets(engine)


@router.get("/api/runs")
async def runs(
    engine: Engine,
    limit: Annotated[int, Query(ge=1, le=200)] = PAGE_SIZE,
    before: Id | None = None,
) -> list[RunInfo]:
    """Newest first. For the next page, pass the last id you got as `before`."""
    return await list_runs(engine, limit, before)


@router.get("/api/comparisons")
async def comparison(
    engine: Engine, baseline: Id, candidate: Id, scorer: Id
) -> Comparison:
    try:
        return await compare_runs(engine, baseline, candidate, scorer)
    except ComparisonError as error:
        raise HTTPException(400, str(error)) from error


@router.get("/", response_class=HTMLResponse)
async def runs_page(
    request: Request, engine: Engine, before: Id | None = None
) -> HTMLResponse:
    found = await list_runs(engine, PAGE_SIZE, before)
    scorers = {score.scorer_id: score.scorer for run in found for score in run.scores}
    return templates.TemplateResponse(
        request,
        "runs.html",
        {
            "runs": found,
            "scorers": scorers,
            "next": found[-1].id if len(found) == PAGE_SIZE else None,
        },
    )


@router.get("/compare", response_class=HTMLResponse)
async def compare_page(
    request: Request, engine: Engine, baseline: Id, candidate: Id, scorer: Id
) -> HTMLResponse:
    context: dict[str, Any] = {"baseline": baseline, "candidate": candidate}
    try:
        result = await compare_runs(engine, baseline, candidate, scorer)
    except ComparisonError as error:
        return templates.TemplateResponse(
            request, "compare.html", {**context, "error": str(error)}, status_code=400
        )
    worst = result.regressions[:PAGE_SIZE]
    answers = await load_answers(
        engine, baseline, candidate, [case.case_number for case in worst]
    )
    return templates.TemplateResponse(
        request,
        "compare.html",
        {**context, "comparison": result, "worst": worst, "answers": answers},
    )


@router.get("/calibration", response_class=HTMLResponse)
def calibration_page(request: Request) -> HTMLResponse:
    """The report saved by scripts/calibrate_judge.py --save."""
    report = json.loads((HERE / "calibration_report.json").read_text("utf-8"))
    return templates.TemplateResponse(request, "calibration.html", {"report": report})
