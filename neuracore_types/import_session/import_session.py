"""Import sessions: one dataset import and the recordings it selected.

Each imported recording carries an ``item_key`` that names its source item and
stays the same when the import is resumed. A session saves at most one
recording per item key, and it is complete once every selected item has been
saved.
"""

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt

from neuracore_types.timestamps import TimestampUs

# Item keys are primary key values; 512 characters keeps a UTF-8 key inside a
# PostgreSQL B-tree entry.
IMPORT_SESSION_ITEM_KEY_MAX_LENGTH = 512
IMPORT_SESSION_FINGERPRINT_MAX_LENGTH = 128
IMPORT_SESSION_LABEL_MAX_LENGTH = 128


class ImportSessionCreateRequest(BaseModel):
    """Request to start an import of selected items into a dataset for a robot.

    Creating is idempotent: the same robot, dataset, fingerprint and label
    always name the same session, so a rerun resumes it.

    Attributes:
        expected_recording_count: How many items the import selected. It must
            match the count of an existing session with the same identity.
        fingerprint: Identifies the import source and the items it selected.
        label: Starts a separate session for the same source when set.
    """

    robot_id: str
    dataset_id: str
    expected_recording_count: PositiveInt
    fingerprint: str = Field(
        min_length=1, max_length=IMPORT_SESSION_FINGERPRINT_MAX_LENGTH
    )
    label: str | None = Field(
        default=None, min_length=1, max_length=IMPORT_SESSION_LABEL_MAX_LENGTH
    )


class ImportSession(BaseModel):
    """An import session and how far its recordings have been saved.

    Attributes:
        recording_count: Distinct item keys with a saved, undeleted recording.
        is_complete: Whether recording_count has reached expected_recording_count.
    """

    id: str
    org_id: str
    robot_id: str
    dataset_id: str
    created_by: str
    created_at: datetime
    expected_recording_count: PositiveInt
    recording_count: NonNegativeInt
    is_complete: bool


class ImportRecordingStartRequest(BaseModel):
    """Request to start the recording of one item of an import session.

    The session sets the robot and dataset the recording is saved for.

    Attributes:
        item_key: The source item, the same each time the import is resumed.
        start_time: Client-side Unix timestamp of the recording start.
        start_timestamp_us: Start of the recording in integer microseconds on
            the data clock.
    """

    item_key: str = Field(min_length=1, max_length=IMPORT_SESSION_ITEM_KEY_MAX_LENGTH)
    start_time: float
    start_timestamp_us: TimestampUs | None = None


class ImportSessionItemState(str, Enum):
    """Which item keys of an import session to list.

    SAVED keys have a saved recording. IN_FLIGHT keys have a stopped recording
    that is still uploading, so sending the item again is not needed yet.
    """

    SAVED = "saved"
    IN_FLIGHT = "in_flight"


class ImportSessionItemKeysPage(BaseModel):
    """A page of an import session's item keys in ascending order.

    Attributes:
        next_cursor: Pass back as ``cursor`` for the next page; None on the
            last page.
    """

    item_keys: list[str]
    next_cursor: str | None = None
