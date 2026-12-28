import pytest
from alembic import command
from alembic.config import Config
from conftest import run_sql
from sqlalchemy.exc import IntegrityError

from eval_platform.models import Base

TABLES = "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"


def test_migration_matches_models(db: str, alembic_config: Config) -> None:
    assert {row[0] for row in run_sql(db, TABLES)} == {
        *Base.metadata.tables,
        "alembic_version",
    }
    command.check(alembic_config)  # raises if the models have changed since


def test_downgrade_removes_everything(db: str, alembic_config: Config) -> None:
    try:
        command.downgrade(alembic_config, "base")
        assert run_sql(db, TABLES) == [("alembic_version",)]
    finally:
        command.upgrade(alembic_config, "head")


SETUP = (
    "INSERT INTO datasets (name) VALUES ('d')",
    "INSERT INTO dataset_versions (dataset_id, content_hash) VALUES (1, 'h')",
    "INSERT INTO test_cases (dataset_version_id, position, data) VALUES (1, 0, '{}')",
    "INSERT INTO targets (name, model, prompt_template, params)"
    " VALUES ('t', 'm', '', '{}')",
    "INSERT INTO runs (dataset_version_id, target_id) VALUES (1, 1)",
    "INSERT INTO outputs (run_id, test_case_id, text, latency_ms) VALUES (1, 1, '', 1)",
    "INSERT INTO human_labels (output_id, rater, criterion, value)"
    " VALUES (1, 'r', 'c', 1)",
)


@pytest.mark.parametrize(
    ("statement", "constraint"),
    [
        (SETUP[5], "uq_outputs_run_id_test_case_id"),
        (SETUP[6], "uq_human_labels"),
        ("UPDATE runs SET status = 'paused'", "ck_runs_status"),
        ("DELETE FROM test_cases", "fk_outputs_test_case_id_test_cases"),
    ],
    ids=["duplicate-output", "duplicate-label", "unknown-status", "case-in-use"],
)
def test_database_rejects(db: str, statement: str, constraint: str) -> None:
    run_sql(db, *SETUP)
    with pytest.raises(IntegrityError, match=constraint):
        run_sql(db, statement)
