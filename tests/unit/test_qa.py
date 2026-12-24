"""Tests for QA reasons, findings and tags."""

import pytest
from pydantic import ValidationError

from neuracore_types import (
    DATASET_QA_FAILURE_REASON_DESCRIPTIONS,
    RECORDING_QA_FAILURE_REASON_DESCRIPTIONS,
    DatasetQAFailureReason,
    DatasetQAFinding,
    DatasetQATag,
    RecordingQAFailureReason,
    RecordingQAFinding,
    RecordingQATag,
    dataset_qa_tags_from_findings,
    is_qa_tag_name,
)

RECORDING_FINDING = RecordingQAFinding(
    reason=RecordingQAFailureReason.LARGE_GAPS, start_time=1.0, end_time=2.0
)
DATASET_FINDING = DatasetQAFinding(
    reason=DatasetQAFailureReason.EPISODE_LENGTH_OUTLIER, recording_ids=["recording-1"]
)


@pytest.mark.parametrize(
    ("reasons", "descriptions"),
    [
        (RecordingQAFailureReason, RECORDING_QA_FAILURE_REASON_DESCRIPTIONS),
        (DatasetQAFailureReason, DATASET_QA_FAILURE_REASON_DESCRIPTIONS),
    ],
)
def test_every_reason_has_a_description(reasons, descriptions):
    assert set(descriptions) == set(reasons)


def test_a_finding_takes_its_description_from_its_level():
    assert RECORDING_FINDING.description == "Large gaps in data"
    assert DATASET_FINDING.description == "Unusual episode length"


def test_reason_values_are_unique_across_levels():
    recording_values = {reason.value for reason in RecordingQAFailureReason}
    dataset_values = {reason.value for reason in DatasetQAFailureReason}

    assert not recording_values & dataset_values


@pytest.mark.parametrize("reason", list(DatasetQAFailureReason))
def test_a_dataset_reason_is_not_a_recording_tag_name(reason):
    assert not is_qa_tag_name(reason.value)


@pytest.mark.parametrize(
    "value",
    [
        RECORDING_FINDING,
        DATASET_FINDING,
        RecordingQATag(
            reason=RecordingQAFailureReason.LARGE_GAPS, findings=[RECORDING_FINDING]
        ),
        DatasetQATag(
            reason=DatasetQAFailureReason.EPISODE_LENGTH_OUTLIER,
            findings=[DATASET_FINDING],
        ),
    ],
)
def test_findings_and_tags_survive_a_json_round_trip(value):
    assert type(value).model_validate_json(value.model_dump_json()) == value


@pytest.mark.parametrize(
    ("finding_type", "reason"),
    [
        (RecordingQAFinding, DatasetQAFailureReason.MISSING_DATA_TYPES),
        (DatasetQAFinding, RecordingQAFailureReason.LARGE_GAPS),
    ],
)
def test_a_finding_rejects_the_reasons_of_another_level(finding_type, reason):
    with pytest.raises(ValidationError):
        finding_type.model_validate({"reason": reason.value})


def test_a_tag_rejects_a_finding_with_another_reason():
    with pytest.raises(ValidationError, match="must have its reason"):
        DatasetQATag(
            reason=DatasetQAFailureReason.MISSING_DATA_TYPES, findings=[DATASET_FINDING]
        )


def test_a_tag_needs_a_finding():
    with pytest.raises(ValidationError):
        DatasetQATag(reason=DatasetQAFailureReason.MISSING_DATA_TYPES, findings=[])


def test_dataset_findings_group_into_one_tag_per_reason_in_display_order():
    first_outlier = DATASET_FINDING
    second_outlier = DatasetQAFinding(
        reason=DatasetQAFailureReason.EPISODE_LENGTH_OUTLIER,
        recording_ids=["recording-2"],
    )
    missing = DatasetQAFinding(reason=DatasetQAFailureReason.MISSING_DATA_TYPES)

    tags = dataset_qa_tags_from_findings([first_outlier, missing, second_outlier])

    assert tags == [
        DatasetQATag(
            reason=DatasetQAFailureReason.MISSING_DATA_TYPES, findings=[missing]
        ),
        DatasetQATag(
            reason=DatasetQAFailureReason.EPISODE_LENGTH_OUTLIER,
            findings=[first_outlier, second_outlier],
        ),
    ]
