"""Tests for QA findings and tags."""

import pytest
from pydantic import ValidationError

from neuracore_types import (
    DatasetQAFinding,
    DatasetQATag,
    QAFailureReason,
    RecordingQAFinding,
    RecordingQATag,
    dataset_qa_tags_from_findings,
)

BUILT_IN_FINDING = RecordingQAFinding.model_validate(
    {"reason": QAFailureReason.LARGE_GAPS, "start_time": 1.0, "end_time": 2.0}
)
FINDING_WITH_OTHER_REASON = RecordingQAFinding(
    reason="GRIPPER_NEVER_CLOSES", description="Gripper never closes"
)
FINDING_OF_ONE_RECORDING = DatasetQAFinding(
    reason="EPISODE_LENGTH_OUTLIER",
    description="Unusual episode length",
    message="42 s long, typical is 10 s",
    recording_id="recording-1",
)
FINDING_OF_THE_WHOLE_DATASET = DatasetQAFinding(
    reason="TOO_FEW_RECORDINGS",
    description="Too few recordings",
    message="2 recordings, at least 10 expected",
)


@pytest.mark.parametrize(
    "finding_or_tag",
    [
        BUILT_IN_FINDING,
        FINDING_WITH_OTHER_REASON,
        FINDING_OF_ONE_RECORDING,
        FINDING_OF_THE_WHOLE_DATASET,
        RecordingQATag(reason=QAFailureReason.LARGE_GAPS, findings=[BUILT_IN_FINDING]),
        RecordingQATag(
            reason="GRIPPER_NEVER_CLOSES", findings=[FINDING_WITH_OTHER_REASON]
        ),
        DatasetQATag(
            reason="EPISODE_LENGTH_OUTLIER", findings=[FINDING_OF_ONE_RECORDING]
        ),
    ],
)
def test_findings_and_tags_survive_a_json_round_trip(finding_or_tag):
    json_text = finding_or_tag.model_dump_json()

    assert type(finding_or_tag).model_validate_json(json_text) == finding_or_tag


@pytest.mark.parametrize("reason", list(QAFailureReason))
def test_a_built_in_reason_describes_itself(reason):
    finding = RecordingQAFinding.model_validate({"reason": reason.value})

    assert finding.description


def test_a_finding_keeps_the_description_it_is_given():
    finding = RecordingQAFinding(
        reason=QAFailureReason.LARGE_GAPS, description="Gap in the camera data"
    )

    assert finding.description == "Gap in the camera data"


def test_a_finding_with_another_reason_needs_a_description():
    with pytest.raises(ValidationError, match="description"):
        RecordingQAFinding.model_validate({"reason": "GRIPPER_NEVER_CLOSES"})


def test_a_tag_rejects_a_finding_with_another_reason():
    with pytest.raises(ValidationError, match="must have the tag reason"):
        DatasetQATag(reason="TOO_FEW_RECORDINGS", findings=[FINDING_OF_ONE_RECORDING])


@pytest.mark.parametrize("tag_type", [RecordingQATag, DatasetQATag])
def test_a_tag_needs_a_finding(tag_type):
    with pytest.raises(ValidationError):
        tag_type(reason=QAFailureReason.LARGE_GAPS, findings=[])


def test_dataset_findings_group_into_one_tag_per_reason_in_input_order():
    second_outlier = FINDING_OF_ONE_RECORDING.model_copy(
        update={"recording_id": "recording-2"}
    )

    tags = dataset_qa_tags_from_findings(
        [FINDING_OF_ONE_RECORDING, FINDING_OF_THE_WHOLE_DATASET, second_outlier]
    )

    assert tags == [
        DatasetQATag(
            reason="EPISODE_LENGTH_OUTLIER",
            findings=[FINDING_OF_ONE_RECORDING, second_outlier],
        ),
        DatasetQATag(
            reason="TOO_FEW_RECORDINGS", findings=[FINDING_OF_THE_WHOLE_DATASET]
        ),
    ]
