"""Tests for the dataset model."""

import pytest

from neuracore_types import Dataset, DatasetQAFinding, DatasetQATag

REQUIRED_VALUES = {"id": "dataset", "name": "name", "created_at": 0, "modified_at": 0}
QA_TAG = DatasetQATag(
    reason="TOO_FEW_RECORDINGS",
    findings=[
        DatasetQAFinding(
            reason="TOO_FEW_RECORDINGS",
            description="Too few recordings",
            message="2 recordings, at least 10 expected",
        )
    ],
)


@pytest.mark.parametrize(
    ("tag_values", "expected_user_tags"),
    [
        ({}, []),
        ({"tags": None}, []),
        ({"tags": ["pick"]}, ["pick"]),
        ({"user_tags": ["pick"]}, ["pick"]),
        ({"user_tags": ["pick"], "tags": ["place"]}, ["pick"]),
        ({"user_tags": [], "tags": ["place"]}, []),
    ],
)
def test_user_tags_are_read_from_either_tag_field(tag_values, expected_user_tags):
    dataset = Dataset.model_validate({**REQUIRED_VALUES, **tag_values})

    assert dataset.user_tags == expected_user_tags
    assert dataset.tags == expected_user_tags


def test_a_dataset_keeps_user_and_qa_tags_apart_in_json():
    dataset = Dataset(**REQUIRED_VALUES, user_tags=["pick"], qa_tags=[QA_TAG])

    assert dataset.model_dump(mode="json")["tags"] == ["pick"]
    assert Dataset.model_validate_json(dataset.model_dump_json()) == dataset
