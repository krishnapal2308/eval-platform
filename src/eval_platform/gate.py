"""Decide whether a comparison is good enough to accept the new version."""

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from eval_platform.comparison import Comparison


class GateConfigError(Exception):
    """The gate file is wrong."""


class GateConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    # In the scorer's own units: 0.02 is 2 points for a scorer that gives 0 to 1.
    max_drop: float = Field(ge=0)
    critical_tag: str | None = None


@dataclass(frozen=True)
class GateResult:
    failures: list[str]
    warnings: list[str]

    @property
    def passed(self) -> bool:
        return not self.failures


def load_gate(path: Path) -> GateConfig:
    try:
        return GateConfig.model_validate(yaml.safe_load(path.read_bytes()))
    except (yaml.YAMLError, ValidationError) as error:
        raise GateConfigError(f"{path}: {error}") from error


def check_gate(comparison: Comparison, config: GateConfig) -> GateResult:
    failures, warnings = [], []

    overall = comparison.overall
    # The tiny allowance stops rounding, as in 0.98 - 1.0, from breaking the limit.
    if -overall.mean > config.max_drop + 1e-9:
        drop = (
            f"the mean score changed by {overall.mean:+.3f} "
            f"(95% interval {overall.low:+.3f} to {overall.high:+.3f}), "
            f"past the limit of -{config.max_drop}"
        )
        if overall.high < 0:
            failures.append(drop)
        else:
            warnings.append(f"inconclusive: {drop}, but it may be noise; add cases")

    if config.critical_tag is not None:
        worse = [
            case.case_number
            for case in comparison.regressions
            if config.critical_tag in case.tags
        ]
        if worse:
            failures.append(f"'{config.critical_tag}' cases got worse: {worse}")
        if config.critical_tag not in comparison.by_tag:
            warnings.append(f"no compared case is tagged '{config.critical_tag}'")

    # Otherwise a run that crashed on the hard cases could look better.
    if comparison.only_before:
        failures.append(f"no score in the new run for cases {comparison.only_before}")
    if comparison.only_after:
        failures.append(f"no score in the baseline for cases {comparison.only_after}")
    return GateResult(failures, warnings)
