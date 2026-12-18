"""Unit tests for the local training job request and the local run report timeout."""

import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from neuracore_types import (
    LOCAL_TRAINING_RUN_REPORT_TIMEOUT_SECONDS,
    LocalTrainingJobRequest,
    SynchronizationDetails,
)

CONSTANTS_TS = Path(__file__).parents[3] / "neuracore_types" / "constants.ts"
IDEMPOTENCY_KEY = "0b0e5c63-56c4-4d0e-9a35-3b1d1e9f2a7c"
REQUEST_WITHOUT_KEY = {
    "dataset_id": "dataset",
    "name": "local run",
    "algorithm_id": "algorithm",
    "algorithm_config": {"batch_size": 8},
    "synchronization_details": SynchronizationDetails(frequency=10).model_dump(
        mode="json"
    ),
    "input_cross_embodiment_description": {},
    "output_cross_embodiment_description": {},
}


def test_request_without_idempotency_key_is_valid():
    request = LocalTrainingJobRequest.model_validate(REQUEST_WITHOUT_KEY)

    assert request.model_dump(mode="json") == {
        **REQUEST_WITHOUT_KEY,
        "idempotency_key": None,
    }


def test_idempotency_key_survives_a_json_round_trip():
    request = LocalTrainingJobRequest.model_validate(
        {**REQUEST_WITHOUT_KEY, "idempotency_key": IDEMPOTENCY_KEY}
    )

    loaded = LocalTrainingJobRequest.model_validate_json(request.model_dump_json())

    assert isinstance(loaded.idempotency_key, str)
    assert loaded.idempotency_key == IDEMPOTENCY_KEY


@pytest.mark.parametrize(
    "value", [IDEMPOTENCY_KEY.upper(), IDEMPOTENCY_KEY.replace("-", "")]
)
def test_idempotency_key_spellings_of_one_uuid_are_equal(value):
    request = LocalTrainingJobRequest.model_validate(
        {**REQUEST_WITHOUT_KEY, "idempotency_key": value}
    )

    assert request.idempotency_key == IDEMPOTENCY_KEY


@pytest.mark.parametrize("value", ["not-a-uuid", 12, "0b0e5c63-56c4-4d0e-9a35"])
def test_idempotency_key_that_is_not_a_uuid_is_rejected(value):
    with pytest.raises(ValidationError):
        LocalTrainingJobRequest.model_validate(
            {**REQUEST_WITHOUT_KEY, "idempotency_key": value}
        )


def test_typescript_report_timeout_matches_python_report_timeout():
    match = re.search(
        r"export const LOCAL_TRAINING_RUN_REPORT_TIMEOUT_SECONDS = ([\d_]+);",
        CONSTANTS_TS.read_text(),
    )
    assert match is not None
    assert int(match.group(1)) == LOCAL_TRAINING_RUN_REPORT_TIMEOUT_SECONDS
