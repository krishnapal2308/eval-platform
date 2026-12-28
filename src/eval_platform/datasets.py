import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import insert, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from eval_platform.models import Dataset, DatasetVersion, TestCase


class DatasetError(Exception):
    """The file can't be imported."""


@dataclass
class ImportResult:
    version_id: int
    content_hash: str
    case_count: int
    created: bool


def _reject_constant(name: str) -> None:
    raise ValueError(f"{name} is not valid JSON")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read one JSON object per line, skipping blank lines."""
    rows = []
    with path.open("rb") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                # Python accepts NaN and Infinity by default; Postgres does not.
                row = json.loads(line, parse_constant=_reject_constant)
            except ValueError as error:
                raise DatasetError(f"line {number}: {error}") from error
            if not isinstance(row, dict):
                raise DatasetError(f"line {number}: expected a JSON object")
            rows.append(row)
    if not rows:
        raise DatasetError("the file has no rows")
    return rows


def content_hash(rows: list[dict[str, Any]]) -> str:
    """Hash the rows so key order and spacing don't matter, but row order does."""
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


async def import_dataset(
    session: AsyncSession, name: str, rows: list[dict[str, Any]]
) -> ImportResult:
    """Store the rows as a new version, or find the version that already has them.

    The caller commits. The unique constraints decide who wins if two imports race.
    """
    digest = content_hash(rows)
    await session.execute(pg_insert(Dataset).values(name=name).on_conflict_do_nothing())
    dataset_id = (
        await session.execute(select(Dataset.id).where(Dataset.name == name))
    ).scalar_one()

    new_id = (
        await session.execute(
            pg_insert(DatasetVersion)
            .values(dataset_id=dataset_id, content_hash=digest)
            .on_conflict_do_nothing()
            .returning(DatasetVersion.id)
        )
    ).scalar_one_or_none()
    if new_id is not None:
        await session.execute(
            insert(TestCase),
            [
                {"dataset_version_id": new_id, "position": position, "data": row}
                for position, row in enumerate(rows)
            ],
        )
        return ImportResult(new_id, digest, len(rows), created=True)

    existing_id = (
        await session.execute(
            select(DatasetVersion.id).where(
                DatasetVersion.dataset_id == dataset_id,
                DatasetVersion.content_hash == digest,
            )
        )
    ).scalar_one()
    return ImportResult(existing_id, digest, len(rows), created=False)
