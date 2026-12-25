"""Result types for recording and dataset QA checks."""

from collections.abc import Sequence
from enum import Enum
from typing import Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    WithJsonSchema,
    computed_field,
    model_validator,
)

from neuracore_types.nc_data import DataType
from neuracore_types.utils.pydantic_to_ts import (
    REQUIRED_WITH_DEFAULT_FLAG,
    fix_required_with_defaults,
)


class QAFailureReason(str, Enum):
    """Base class of the reasons why data can fail QA.

    Each QA level declares its reasons in a subclass.
    """


class RecordingQAFailureReason(QAFailureReason):
    """Reasons why a recording can fail QA.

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


RECORDING_QA_FAILURE_REASON_DESCRIPTIONS: dict[RecordingQAFailureReason, str] = {
    RecordingQAFailureReason.LARGE_GAPS: "Large gaps in data",
    RecordingQAFailureReason.INCONSISTENT_START_TIME: "Inconsistent start time",
    RecordingQAFailureReason.INCONSISTENT_END_TIME: "Inconsistent end time",
    RecordingQAFailureReason.TOO_FEW_POINTS: "Too few data points",
    RecordingQAFailureReason.LOW_COVERAGE: "Low data coverage",
    RecordingQAFailureReason.STILL_LEADING: "Stationary at start",
    RecordingQAFailureReason.STILL_MID: "Stationary mid-recording",
    RecordingQAFailureReason.STILL_TRAILING: "Stationary at end",
    RecordingQAFailureReason.NEVER_MOVED: "No movement detected",
    RecordingQAFailureReason.TRACKING_ERROR: "Tracking error",
}


class DatasetQAFailureReason(QAFailureReason):
    """Reasons why a dataset can fail QA.

    The declaration order is the display order, most important first.
    """

    MISSING_DATA_TYPES = "MISSING_DATA_TYPES"
    EPISODE_LENGTH_OUTLIER = "EPISODE_LENGTH_OUTLIER"


DATASET_QA_FAILURE_REASON_DESCRIPTIONS: dict[DatasetQAFailureReason, str] = {
    DatasetQAFailureReason.MISSING_DATA_TYPES: "Missing data types",
    DatasetQAFailureReason.EPISODE_LENGTH_OUTLIER: "Unusual episode length",
}


class TraceIdentifier(BaseModel):
    """Identifies a single raw trace within a recording."""

    data_type: DataType
    sensor_name: str

    model_config = ConfigDict(frozen=True, json_schema_extra=fix_required_with_defaults)


# QAFailureReason has no members, so its own schema is an enum without values.
_AnyQAFailureReason = Annotated[QAFailureReason, WithJsonSchema({"type": "string"})]


class QAFinding(BaseModel):
    """Base class of one QA failure at any QA level.

    Attributes:
        reason: Why the data failed QA.
    """

    reason: _AnyQAFailureReason

    model_config = ConfigDict(frozen=True, json_schema_extra=fix_required_with_defaults)


class RecordingQAFinding(QAFinding):
    """One QA failure: why it failed, where in time, and optionally which trace.

    A recording that fails QA has one QA tag per failure reason. The findings
    of that reason are the evidence in the tag. ``start_time`` / ``end_time``
    are the failing interval when the check has one. ``trace`` is unset for
    recording-wide findings.
    """

    reason: RecordingQAFailureReason
    start_time: float | None = Field(
        default=None, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    end_time: float | None = Field(
        default=None, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    trace: TraceIdentifier | None = Field(
        default=None, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def description(self) -> str:
        """Human-readable description of the failure reason."""
        return RECORDING_QA_FAILURE_REASON_DESCRIPTIONS[self.reason]


class DatasetQAFinding(QAFinding):
    """One QA failure of a dataset and the recordings that cause it.

    Attributes:
        reason: Why the dataset failed QA.
        recording_ids: Recordings that cause the failure. Empty for a failure
            of the dataset as a whole.
    """

    reason: DatasetQAFailureReason
    recording_ids: list[str] = Field(
        default_factory=list, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )

    @computed_field  # type: ignore[prop-decorator]
    @property
    def description(self) -> str:
        """Human-readable description of the failure reason."""
        return DATASET_QA_FAILURE_REASON_DESCRIPTIONS[self.reason]


class QATag(BaseModel):
    """Base class of a tag that QA attaches to the data it checked.

    Attributes:
        reason: Failure reason that identifies the tag.
        findings: Evidence behind the tag. Every finding has the tag reason.
    """

    reason: _AnyQAFailureReason
    findings: Sequence[QAFinding] = Field(min_length=1)

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def _check_finding_reasons(self) -> "QATag":
        if any(finding.reason != self.reason for finding in self.findings):
            raise ValueError(
                f"Every finding of QA tag {self.reason.value} must have its reason"
            )
        return self


class RecordingQATag(QATag):
    """A QA tag on a recording."""

    reason: RecordingQAFailureReason
    findings: list[RecordingQAFinding] = Field(min_length=1)


class DatasetQATag(QATag):
    """A QA tag on a dataset."""

    reason: DatasetQAFailureReason
    findings: list[DatasetQAFinding] = Field(min_length=1)


def dataset_qa_tags_from_findings(
    findings: list[DatasetQAFinding],
) -> list[DatasetQATag]:
    """Group QA findings into one QA tag per failure reason.

    Args:
        findings: QA findings of one dataset.

    Returns:
        The QA tags in DatasetQAFailureReason declaration order. Each tag keeps
        its findings in input order.
    """
    findings_by_reason: dict[DatasetQAFailureReason, list[DatasetQAFinding]] = {
        reason: [] for reason in DatasetQAFailureReason
    }
    for finding in findings:
        findings_by_reason[finding.reason].append(finding)
    return [
        DatasetQATag(reason=reason, findings=reason_findings)
        for reason, reason_findings in findings_by_reason.items()
        if reason_findings
    ]
