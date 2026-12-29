"""Result types for recording and dataset QA checks."""

from collections.abc import Sequence
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from neuracore_types.nc_data import DataType
from neuracore_types.utils.pydantic_to_ts import (
    REQUIRED_WITH_DEFAULT_FLAG,
    fix_required_with_defaults,
)


class QAFailureReason(str, Enum):
    """Reasons why a recording can fail a built-in QA check.

    The declaration order is the display order, most important first.
    """

    NEVER_MOVED = "NEVER_MOVED"
    TRACKING_ERROR = "TRACKING_ERROR"
    LARGE_GAPS = "LARGE_GAPS"
    LOW_COVERAGE = "LOW_COVERAGE"
    TOO_FEW_POINTS = "TOO_FEW_POINTS"
    INCONSISTENT_START_TIME = "INCONSISTENT_START_TIME"
    INCONSISTENT_END_TIME = "INCONSISTENT_END_TIME"
    STILL_MID = "STILL_MID"
    STILL_LEADING = "STILL_LEADING"
    STILL_TRAILING = "STILL_TRAILING"


QA_FAILURE_REASON_DESCRIPTIONS: dict[QAFailureReason, str] = {
    QAFailureReason.LARGE_GAPS: "Large gaps in data",
    QAFailureReason.INCONSISTENT_START_TIME: "Inconsistent start time",
    QAFailureReason.INCONSISTENT_END_TIME: "Inconsistent end time",
    QAFailureReason.TOO_FEW_POINTS: "Too few data points",
    QAFailureReason.LOW_COVERAGE: "Low data coverage",
    QAFailureReason.STILL_LEADING: "Stationary at start",
    QAFailureReason.STILL_MID: "Stationary mid-recording",
    QAFailureReason.STILL_TRAILING: "Stationary at end",
    QAFailureReason.NEVER_MOVED: "No movement detected",
    QAFailureReason.TRACKING_ERROR: "Tracking error",
}


class TraceIdentifier(BaseModel):
    """Identifies a single raw trace within a recording."""

    data_type: DataType
    sensor_name: str

    model_config = ConfigDict(frozen=True, json_schema_extra=fix_required_with_defaults)


class QAFinding(BaseModel):
    """Base class of one QA failure at any QA level.

    Attributes:
        reason: Why the data failed QA. Findings with the same reason belong to
            the same QA tag.
        description: Human-readable description of the failure reason.
    """

    reason: str
    description: str

    model_config = ConfigDict(frozen=True, json_schema_extra=fix_required_with_defaults)


class RecordingQAFinding(QAFinding):
    """One QA failure: why it failed, where in time, and optionally which trace.

    A recording that fails QA has one QA tag per failure reason. The findings
    of that reason are the evidence in the tag. ``start_time`` / ``end_time``
    are the failing interval when the check has one. ``trace`` is unset for
    recording-wide findings. A finding with a QAFailureReason takes the
    description of that reason when it has none.
    """

    start_time: float | None = Field(
        default=None, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    end_time: float | None = Field(
        default=None, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    trace: TraceIdentifier | None = Field(
        default=None, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )

    @model_validator(mode="before")
    @classmethod
    def _describe_built_in_reason(cls, data: Any) -> Any:
        if not isinstance(data, dict) or data.get("description") is not None:
            return data
        for reason, description in QA_FAILURE_REASON_DESCRIPTIONS.items():
            if data.get("reason") == reason:
                return {**data, "description": description}
        return data


class DatasetQAFinding(QAFinding):
    """One QA failure of a dataset, and optionally the recording that causes it.

    Attributes:
        reason: Why the dataset failed QA. The dataset check defines it.
        description: Human-readable description of the failure reason.
        message: Human-readable details of this failure.
        recording_id: Recording that causes the failure. Unset for a failure of
            the dataset as a whole.
    """

    message: str
    recording_id: str | None = Field(
        default=None, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )


class QATag(BaseModel):
    """Base class of a tag that QA attaches to the data it checked.

    Attributes:
        reason: Failure reason that identifies the tag.
        findings: Evidence behind the tag. Every finding has the tag reason.
    """

    reason: str
    findings: Sequence[QAFinding] = Field(min_length=1)

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def _check_finding_reasons(self) -> "QATag":
        if any(finding.reason != self.reason for finding in self.findings):
            raise ValueError("Every finding of a QA tag must have the tag reason")
        return self


class RecordingQATag(QATag):
    """A QA tag on a recording."""

    findings: list[RecordingQAFinding] = Field(min_length=1)


class DatasetQATag(QATag):
    """A QA tag on a dataset."""

    findings: list[DatasetQAFinding] = Field(min_length=1)


def dataset_qa_tags_from_findings(
    findings: list[DatasetQAFinding],
) -> list[DatasetQATag]:
    """Group QA findings into one QA tag per failure reason.

    Args:
        findings: QA findings of one dataset.

    Returns:
        The QA tags in the order their reasons first appear. Each tag keeps its
        findings in input order.
    """
    findings_by_reason: dict[str, list[DatasetQAFinding]] = {}
    for finding in findings:
        findings_by_reason.setdefault(finding.reason, []).append(finding)
    return [
        DatasetQATag(reason=reason, findings=reason_findings)
        for reason, reason_findings in findings_by_reason.items()
    ]
