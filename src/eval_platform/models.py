from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    MetaData,
    UniqueConstraint,
    false,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    # Predictable constraint names, so later migrations can refer to them.
    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )
    type_annotation_map = {
        int: BigInteger,
        datetime: DateTime(timezone=True),
        dict[str, Any]: JSONB,
    }


# A unique constraint also creates an index on its columns, usable for lookups on the
# first one. Foreign keys that don't come first in one get their own index.


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class DatasetVersion(Base):
    """A fixed snapshot of a dataset, identified by the hash of its content."""

    __tablename__ = "dataset_versions"
    __table_args__ = (UniqueConstraint("dataset_id", "content_hash"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id"))
    content_hash: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class TestCase(Base):
    """One row of the imported file."""

    __tablename__ = "test_cases"
    __table_args__ = (UniqueConstraint("dataset_version_id", "position"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_version_id: Mapped[int] = mapped_column(ForeignKey("dataset_versions.id"))
    position: Mapped[int]
    data: Mapped[dict[str, Any]]


class Target(Base):
    """What is being evaluated: a model with its prompt and parameters."""

    __tablename__ = "targets"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(unique=True)
    model: Mapped[str]
    prompt_template: Mapped[str]
    params: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Run(Base):
    """One target run against one dataset version."""

    __tablename__ = "runs"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')", name="status"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    dataset_version_id: Mapped[int] = mapped_column(
        ForeignKey("dataset_versions.id"), index=True
    )
    target_id: Mapped[int] = mapped_column(ForeignKey("targets.id"), index=True)
    status: Mapped[str] = mapped_column(server_default="pending")
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    finished_at: Mapped[datetime | None]


class Output(Base):
    """What the target answered for one test case. At most one per case per run."""

    __tablename__ = "outputs"
    __table_args__ = (UniqueConstraint("run_id", "test_case_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    run_id: Mapped[int] = mapped_column(ForeignKey("runs.id"))
    test_case_id: Mapped[int] = mapped_column(ForeignKey("test_cases.id"), index=True)
    text: Mapped[str]
    latency_ms: Mapped[int]  # of the original call, if this came from the cache
    cache_hit: Mapped[bool] = mapped_column(server_default=false())
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Scorer(Base):
    """A way to score outputs. A new config, e.g. a judge prompt, is a new version."""

    __tablename__ = "scorers"
    __table_args__ = (UniqueConstraint("name", "version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
    version: Mapped[str]
    config: Mapped[dict[str, Any]]


class Score(Base):
    __tablename__ = "scores"
    __table_args__ = (UniqueConstraint("output_id", "scorer_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    output_id: Mapped[int] = mapped_column(ForeignKey("outputs.id"))
    scorer_id: Mapped[int] = mapped_column(ForeignKey("scorers.id"), index=True)
    value: Mapped[float]
    details: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class PairwiseJudgment(Base):
    """An LLM judge's comparison of two answers to the same test case.

    The judge is asked twice, with the answers swapped the second time. All three
    verdicts name the output, not the position it was shown in.
    """

    __tablename__ = "pairwise_judgments"
    __table_args__ = (
        UniqueConstraint("scorer_id", "output_a_id", "output_b_id"),
        # One fixed order, so the same pair can't be stored twice.
        CheckConstraint("output_a_id < output_b_id", name="order"),
        CheckConstraint("verdict IN ('a', 'b', 'tie')", name="verdict"),
        CheckConstraint("first_verdict IN ('a', 'b', 'tie')", name="first_verdict"),
        CheckConstraint("swapped_verdict IN ('a', 'b', 'tie')", name="swapped_verdict"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    scorer_id: Mapped[int] = mapped_column(ForeignKey("scorers.id"))
    output_a_id: Mapped[int] = mapped_column(ForeignKey("outputs.id"), index=True)
    output_b_id: Mapped[int] = mapped_column(ForeignKey("outputs.id"), index=True)
    verdict: Mapped[str]  # a tie if the two below disagree
    first_verdict: Mapped[str]  # with a shown first
    swapped_verdict: Mapped[str]  # with b shown first
    details: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class HumanLabel(Base):
    """A person's rating of one output, or their preference between two.

    With compared_output_id set, value is 1 if output_id won, 0 if it lost, 0.5 if tied.
    """

    __tablename__ = "human_labels"
    __table_args__ = (
        # Without this, NULLs count as different and duplicate ratings get through.
        UniqueConstraint(
            "output_id",
            "compared_output_id",
            "rater",
            "criterion",
            postgresql_nulls_not_distinct=True,
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    output_id: Mapped[int] = mapped_column(ForeignKey("outputs.id"))
    compared_output_id: Mapped[int | None] = mapped_column(
        ForeignKey("outputs.id"), index=True
    )
    rater: Mapped[str]
    criterion: Mapped[str]
    value: Mapped[float]


class LLMCache(Base):
    """Saved LLM replies. The key is a hash of the model, prompt and parameters."""

    __tablename__ = "llm_cache"

    key: Mapped[str] = mapped_column(primary_key=True)
    response: Mapped[dict[str, Any]]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
