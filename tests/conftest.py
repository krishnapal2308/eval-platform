import asyncio
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from eval_platform.db import database_url
from eval_platform.models import Base

TEST_DATABASE = "eval_test"
ROOT = Path(__file__).parent.parent


def run_sql(url: str, *statements: str) -> list[tuple[object, ...]]:
    """Run each statement on its own and return the last one's rows."""

    async def run() -> list[tuple[object, ...]]:
        # CREATE and DROP DATABASE can't run inside a transaction.
        engine = create_async_engine(url, isolation_level="AUTOCOMMIT")
        try:
            async with engine.connect() as conn:
                for statement in statements:
                    result = await conn.execute(text(statement))
                return [tuple(row) for row in result] if result.returns_rows else []
        finally:
            await engine.dispose()

    return asyncio.run(run())


async def run_query(engine: AsyncEngine, sql: str) -> list[tuple[object, ...]]:
    async with engine.connect() as conn:
        return [tuple(row) for row in await conn.execute(text(sql))]


@pytest.fixture
def anyio_backend() -> str:
    """Run tests marked anyio on asyncio."""
    return "asyncio"


@pytest.fixture(scope="session")
def alembic_config() -> Config:
    return Config(toml_file=ROOT / "pyproject.toml")


@pytest.fixture(scope="session")
def migrated_url(alembic_config: Config) -> Iterator[str]:
    """Create an empty test database and migrate it, leaving the dev database alone."""
    dev_url = database_url()
    url = make_url(dev_url).set(database=TEST_DATABASE)
    test_url = url.render_as_string(hide_password=False)
    drop = f"DROP DATABASE IF EXISTS {TEST_DATABASE} WITH (FORCE)"
    run_sql(dev_url, drop, f"CREATE DATABASE {TEST_DATABASE}")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("DATABASE_URL", test_url)
        command.upgrade(alembic_config, "head")
    yield test_url
    run_sql(dev_url, drop)


@pytest.fixture
def db(migrated_url: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Point the app at the test database, with every table empty."""
    monkeypatch.setenv("DATABASE_URL", migrated_url)
    tables = ", ".join(Base.metadata.tables)
    run_sql(migrated_url, f"TRUNCATE {tables} RESTART IDENTITY")
    return migrated_url


@pytest.fixture
async def engine(db: str) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(db)
    yield engine
    await engine.dispose()
