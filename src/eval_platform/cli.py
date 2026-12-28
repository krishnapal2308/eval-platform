import asyncio
from pathlib import Path
from typing import Annotated, Any

import typer
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from eval_platform.datasets import (
    DatasetError,
    ImportResult,
    import_dataset,
    read_jsonl,
)
from eval_platform.db import database_url

app = typer.Typer(no_args_is_help=True)
dataset_app = typer.Typer(no_args_is_help=True, help="Manage datasets.")
app.add_typer(dataset_app, name="dataset")


async def _import(name: str, rows: list[dict[str, Any]]) -> ImportResult:
    engine = create_async_engine(database_url())
    try:
        async with AsyncSession(engine) as session, session.begin():
            return await import_dataset(session, name, rows)
    finally:
        await engine.dispose()


@dataset_app.command("import")
def import_command(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False)],
    name: Annotated[
        str | None, typer.Option(help="Dataset name. Defaults to the file name.")
    ] = None,
) -> None:
    """Import a JSONL file as a dataset version."""
    name = name or file.stem
    try:
        rows = read_jsonl(file)
    except DatasetError as error:
        typer.echo(f"Can't import {file}: {error}", err=True)
        raise typer.Exit(1) from error
    result = asyncio.run(_import(name, rows))
    action = "Created" if result.created else "Already imported as"
    typer.echo(
        f"{action} version {result.version_id} of '{name}': "
        f"{result.case_count} cases, hash {result.content_hash[:12]}"
    )
