"""Tests for the import session models and recording provenance."""

import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from neuracore_types import (
    IMPORT_SESSION_ITEM_KEY_MAX_LENGTH,
    ImportRecordingStartRequest,
    ImportSession,
    ImportSessionCreateRequest,
    ImportSessionItemKeysPage,
    ImportSessionItemState,
    ImportSessionSource,
    PendingRecording,
    Recording,
    RobotInstanceSource,
)

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)
IMPORT_START = {"item_key": "episodes/1.bin", "start_time": 1.0}


CREATE = {"robot_id": "robot", "dataset_id": "dataset", "fingerprint": "f" * 64}


@pytest.mark.parametrize("expected_recording_count", [0, -1])
def test_create_request_needs_a_positive_expected_count(expected_recording_count):
    with pytest.raises(ValidationError, match="expected_recording_count"):
        ImportSessionCreateRequest(
            **CREATE, expected_recording_count=expected_recording_count
        )


def test_create_request_label_is_optional():
    request = ImportSessionCreateRequest(**CREATE, expected_recording_count=1)
    assert request.label is None


@pytest.mark.parametrize(
    "fields",
    [
        {"fingerprint": ""},
        {"fingerprint": "f" * 129},
        {"label": ""},
        {"label": "l" * 129},
    ],
)
def test_create_request_bounds_fingerprint_and_label(fields):
    with pytest.raises(ValidationError):
        ImportSessionCreateRequest(**{**CREATE, **fields}, expected_recording_count=1)


def test_create_request_needs_a_fingerprint():
    with pytest.raises(ValidationError, match="fingerprint"):
        ImportSessionCreateRequest(
            robot_id="robot", dataset_id="dataset", expected_recording_count=1
        )


def test_import_session_round_trips_through_json():
    session = ImportSession(
        id="session",
        org_id="org",
        robot_id="robot",
        dataset_id="dataset",
        created_by="user",
        created_at=NOW,
        expected_recording_count=3,
        recording_count=1,
        is_complete=False,
    )
    payload = json.loads(session.model_dump_json())
    assert ImportSession.model_validate(payload) == session


def test_item_keys_page_defaults_to_the_last_page():
    page = ImportSessionItemKeysPage(item_keys=["a"])
    assert page.next_cursor is None
    assert ImportSessionItemState("in_flight") == ImportSessionItemState.IN_FLIGHT


ROBOT_SOURCE = {"type": "robot_instance", "instance": 2}
IMPORT_SOURCE = {
    "type": "import_session",
    "import_session_id": "session",
    "item_key": "episodes/1.bin",
}


def test_import_start_takes_only_the_item_and_its_start():
    request = ImportRecordingStartRequest(**IMPORT_START)
    assert request.model_dump() == {**IMPORT_START, "start_timestamp_us": None}


@pytest.mark.parametrize(
    "fields",
    [
        {"item_key": ""},
        {"item_key": "a" * (IMPORT_SESSION_ITEM_KEY_MAX_LENGTH + 1)},
        {"start_timestamp_us": 1.5},
        {"start_timestamp_us": -1},
    ],
)
def test_import_start_rejects_an_invalid_item_or_start(fields):
    with pytest.raises(ValidationError):
        ImportRecordingStartRequest(**{**IMPORT_START, **fields})


@pytest.mark.parametrize("field", ["item_key", "start_time"])
def test_import_start_needs_the_item_and_start_time(field):
    fields = dict(IMPORT_START)
    del fields[field]
    with pytest.raises(ValidationError):
        ImportRecordingStartRequest(**fields)


@pytest.mark.parametrize("model", [Recording, PendingRecording])
def test_a_stored_recording_without_a_source_reads_its_instance_as_the_source(model):
    payload = {"id": "rec", "org_id": "org", "progress": 0, "instance": 4}
    recording = model.model_validate(payload)
    assert recording.source == RobotInstanceSource(instance=4)
    assert recording.instance == 4


def test_instance_follows_a_changed_source():
    recording = Recording(id="rec", org_id="org", source=ROBOT_SOURCE)
    recording.source = ImportSessionSource(import_session_id="session", item_key="a")
    assert recording.instance is None
    recording.source = None
    assert recording.instance is None
    assert "instance" not in recording.model_dump()


def test_a_robot_recording_mirrors_its_source_instance():
    recording = Recording(id="rec", org_id="org", source=ROBOT_SOURCE)
    assert recording.instance == 2
    assert recording.model_dump(mode="json")["instance"] == 2
    with pytest.raises(ValidationError, match="does not match"):
        Recording(id="rec", org_id="org", instance=3, source=ROBOT_SOURCE)


def test_an_imported_recording_has_no_robot_instance():
    recording = Recording(id="rec", org_id="org", source=IMPORT_SOURCE)
    assert recording.instance is None
    with pytest.raises(ValidationError, match="no robot instance"):
        Recording(id="rec", org_id="org", instance=0, source=IMPORT_SOURCE)


def test_an_imported_recording_leaves_instance_out_of_its_json():
    """Clients from before import sessions require instance and default it, so
    a null would fail their validation of the whole recording list."""
    recording = Recording(id="rec", org_id="org", source=IMPORT_SOURCE)
    payload = json.loads(recording.model_dump_json())
    assert "instance" not in payload
    assert payload["source"] == IMPORT_SOURCE
    assert Recording.model_validate(payload) == recording


def test_pending_recording_carries_provenance_into_a_recording():
    pending = PendingRecording(
        id="rec", org_id="org", progress=100, source=IMPORT_SOURCE
    )
    recording = Recording.model_validate(
        pending.model_dump(include=set(Recording.model_fields))
    )
    assert recording.source == ImportSessionSource(
        import_session_id="session", item_key="episodes/1.bin"
    )
    assert recording.instance is None
