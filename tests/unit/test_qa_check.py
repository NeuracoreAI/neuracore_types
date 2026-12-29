"""Tests for the base classes of QA checks."""

import pytest

from neuracore_types import (
    DatasetQACheck,
    DatasetQAFinding,
    DataType,
    QAFailureReason,
    RecordingQACheck,
    RecordingQAFinding,
    TraceIdentifier,
    TraceQACheck,
)

GRIPPER_TRACE = TraceIdentifier(
    data_type=DataType.PARALLEL_GRIPPER_OPEN_AMOUNTS, sensor_name="gripper"
)


class EmptyRecordingCheck(RecordingQACheck[list]):
    def findings(self, check_input):
        if not check_input:
            yield self.finding(
                reason=QAFailureReason.TOO_FEW_POINTS,
                start_timestamp_us=1_500_000,
                end_timestamp_us=2_000_000,
            )


class GripperNeverClosesCheck(TraceQACheck[TraceIdentifier]):
    def findings(self, check_input):
        return [
            self.finding(
                check_input,
                reason="GRIPPER_NEVER_CLOSES",
                description="Gripper never closes",
            )
        ]


class EpisodeLengthCheck(DatasetQACheck[dict]):
    def findings(self, check_input):
        return [
            self.finding(
                reason="EPISODE_LENGTH_OUTLIER",
                description="Unusual episode length",
                message=f"{seconds} s long",
                recording_id=recording_id,
            )
            for recording_id, seconds in check_input.items()
            if seconds > 10
        ]


def test_a_recording_check_reports_its_interval_in_seconds():
    assert list(EmptyRecordingCheck().findings([])) == [
        RecordingQAFinding(
            reason=QAFailureReason.TOO_FEW_POINTS,
            description="Too few data points",
            start_time=1.5,
            end_time=2.0,
        )
    ]


def test_a_trace_check_names_the_trace_in_its_finding():
    assert GripperNeverClosesCheck().findings(GRIPPER_TRACE) == [
        RecordingQAFinding(
            reason="GRIPPER_NEVER_CLOSES",
            description="Gripper never closes",
            trace=GRIPPER_TRACE,
        )
    ]


def test_a_dataset_check_names_the_recording_in_its_finding():
    seconds_by_recording = {"recording-1": 42, "recording-2": 9}

    assert EpisodeLengthCheck().findings(seconds_by_recording) == [
        DatasetQAFinding(
            reason="EPISODE_LENGTH_OUTLIER",
            description="Unusual episode length",
            message="42 s long",
            recording_id="recording-1",
        )
    ]


@pytest.mark.parametrize("base_class", [RecordingQACheck, TraceQACheck, DatasetQACheck])
def test_a_check_must_define_its_findings(base_class):
    with pytest.raises(TypeError, match="findings"):
        base_class()
