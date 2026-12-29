import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response, status
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from eval_platform.db import database_url
from eval_platform.web import router

HEALTH_TIMEOUT_SECONDS = 2


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Create one database engine at startup and close it at shutdown."""
    # pre_ping replaces pooled connections that died, e.g. after a Postgres restart.
    engine = create_async_engine(database_url(), pool_pre_ping=True)
    app.state.engine = engine
    yield
    await engine.dispose()


app = FastAPI(title="Eval Platform", lifespan=lifespan)
app.include_router(router)


@app.get("/health")
async def health(request: Request, response: Response) -> dict[str, str]:
    """Return 200 if the database answers a query, 503 if it doesn't."""
    engine: AsyncEngine = request.app.state.engine
    try:
        async with asyncio.timeout(HEALTH_TIMEOUT_SECONDS):
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
    except (SQLAlchemyError, OSError):  # OSError includes TimeoutError
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {"status": "unavailable"}
    return {"status": "ok"}
