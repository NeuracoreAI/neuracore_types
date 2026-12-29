"""Base classes of the QA checks at every QA level."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, Generic, Protocol, TypeVar

from neuracore_types.nc_data import DataType
from neuracore_types.qa.qa import (
    DatasetQAFinding,
    QAFinding,
    RecordingQAFinding,
    TraceIdentifier,
)
from neuracore_types.timestamps import MICROSECONDS_PER_SECOND

QACheckInputT = TypeVar("QACheckInputT")
QAFindingT = TypeVar("QAFindingT", bound=QAFinding)


class SensorTrace(Protocol):
    """A trace that one sensor recorded."""

    @property
    def data_type(self) -> DataType:
        """Data type of the trace."""

    @property
    def sensor_name(self) -> str:
        """Name of the sensor that recorded the trace."""


class QACheck(ABC, Generic[QACheckInputT, QAFindingT]):
    """A QA check at one QA level.

    The input type is the data that the check reads.
    """

    @abstractmethod
    def findings(self, check_input: QACheckInputT) -> Iterable[QAFindingT]:
        """Report the findings of this check for its input.

        Args:
            check_input: The data to check.

        Returns:
            One finding for each failure. Empty if the data passes the check.
        """


class RecordingQACheck(QACheck[QACheckInputT, RecordingQAFinding]):
    """A QA check on a recording as a whole."""

    def finding(
        self,
        *,
        reason: str,
        description: str | None = None,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        trace: TraceIdentifier | None = None,
    ) -> RecordingQAFinding:
        """Build a finding for the recording.

        Args:
            reason: Why this interval failed.
            description: Human-readable description of the reason. Optional for
                a QAFailureReason.
            start_timestamp_us: Start of the failing interval, if known.
            end_timestamp_us: End of the failing interval, if known.
            trace: The affected trace, if the failure is not recording-wide.

        Returns:
            A finding with its interval in seconds.
        """
        return _recording_finding(
            reason=reason,
            description=description,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            trace=trace,
        )


class TraceQACheck(QACheck[QACheckInputT, RecordingQAFinding]):
    """A QA check on one trace of a recording.

    Attributes:
        data_types: Data types of the traces that the check applies to.
    """

    data_types: set[DataType] = set(DataType)

    def finding(
        self,
        trace: SensorTrace,
        *,
        reason: str,
        description: str | None = None,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
    ) -> RecordingQAFinding:
        """Build a finding for a trace.

        Args:
            trace: The affected trace.
            reason: Why this interval failed.
            description: Human-readable description of the reason. Optional for
                a QAFailureReason.
            start_timestamp_us: Start of the failing interval, if known.
            end_timestamp_us: End of the failing interval, if known.

        Returns:
            A finding on the trace, with its interval in seconds.
        """
        return _recording_finding(
            reason=reason,
            description=description,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            trace=TraceIdentifier(
                data_type=trace.data_type, sensor_name=trace.sensor_name
            ),
        )


class DatasetQACheck(QACheck[QACheckInputT, DatasetQAFinding]):
    """A QA check on a dataset as a whole."""

    def finding(
        self,
        *,
        reason: str,
        description: str,
        message: str,
        recording_id: str | None = None,
    ) -> DatasetQAFinding:
        """Build a finding for the dataset.

        Args:
            reason: Why the dataset failed.
            description: Human-readable description of the reason.
            message: Human-readable details of this failure.
            recording_id: Recording that causes the failure, if the failure is
                not dataset-wide.

        Returns:
            A finding on the dataset.
        """
        return DatasetQAFinding(
            reason=reason,
            description=description,
            message=message,
            recording_id=recording_id,
        )


def _recording_finding(
    *,
    reason: str,
    description: str | None,
    start_timestamp_us: int | None,
    end_timestamp_us: int | None,
    trace: TraceIdentifier | None,
) -> RecordingQAFinding:
    finding_values: dict[str, Any] = {
        "reason": reason,
        "start_time": _seconds(start_timestamp_us),
        "end_time": _seconds(end_timestamp_us),
        "trace": trace,
    }
    if description is not None:
        finding_values["description"] = description
    return RecordingQAFinding.model_validate(finding_values)


def _seconds(timestamp_us: int | None) -> float | None:
    if timestamp_us is None:
        return None
    return timestamp_us / MICROSECONDS_PER_SECOND
