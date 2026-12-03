"""Compare reproduced metrics with the seed-0 results reported in the paper."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from virtualcell.ranking import rank_summary

RESOURCE_DIRECTORY = Path(__file__).resolve().parent / "resources"


@dataclass(frozen=True)
class MetricCheck:
    """One reproduced metric next to the value reported in the paper."""

    split: str
    metric: str
    observed: float
    expected: float
    tolerance: float

    @property
    def difference(self) -> float:
        return abs(self.observed - self.expected)

    @property
    def passed(self) -> bool:
        return self.difference <= self.tolerance


@dataclass(frozen=True)
class VerificationReport:
    checks: tuple[MetricCheck, ...]
    missing: tuple[str, ...]
    test_average_rank: float | None
    expected_test_average_rank: float
    tolerance: float

    @property
    def passed(self) -> bool:
        return not self.missing and all(check.passed for check in self.checks)

    def format(self) -> str:
        lines = [f"{'split':<11}{'metric':<26}{'observed':>11}{'paper':>11}{'diff':>10}"]
        for check in self.checks:
            flag = "" if check.passed else "  FAIL"
            lines.append(
                f"{check.split:<11}{check.metric:<26}{check.observed:>11.4f}"
                f"{check.expected:>11.4f}{check.difference:>10.4f}{flag}"
            )
        lines.extend(f"missing: {item}" for item in self.missing)
        if self.test_average_rank is not None:
            lines.append(
                f"test average rank in the 27-entry pool: {self.test_average_rank:.2f} "
                f"(paper: {self.expected_test_average_rank:.2f})"
            )
        return "\n".join(lines)


def verify_results(run_directory: Path) -> VerificationReport:
    """Compare both seed-0 result summaries of a run with the paper's values."""

    run_directory = run_directory.expanduser().resolve()
    reference = json.loads((RESOURCE_DIRECTORY / "reference_metrics.json").read_text())
    tolerance = float(reference["absolute_tolerance"])
    seed = int(reference["response_seed"])
    checks: list[MetricCheck] = []
    missing: list[str] = []
    test_average_rank = None
    for split in ("validation", "test"):
        path = run_directory / "results" / f"{split}_seed{seed}" / "summary.json"
        if not path.exists():
            missing.append(f"{split} summary {path}")
            continue
        observed = json.loads(path.read_text())
        for metric, expected in reference[split].items():
            checks.append(
                MetricCheck(
                    split, metric, float(observed[metric]), float(expected), tolerance
                )
            )
        if split == "test":
            test_average_rank, _ = rank_summary(observed)
    return VerificationReport(
        checks=tuple(checks),
        missing=tuple(missing),
        test_average_rank=test_average_rank,
        expected_test_average_rank=float(reference["test_average_rank"]),
        tolerance=tolerance,
    )
