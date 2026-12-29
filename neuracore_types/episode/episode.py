"""Models for episodes and synchronized data points."""

import time
from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    SerializerFunctionWrapHandler,
    StringConstraints,
    TypeAdapter,
    computed_field,
    field_validator,
    model_serializer,
    model_validator,
)
from pydantic.config import JsonDict

from neuracore_types.episode.recording_tags import (
    RecordingTag,
    check_user_tag_names,
    combine_recording_tags,
    sort_qa_tags,
    split_recording_tags,
)
from neuracore_types.import_session.import_session import (
    IMPORT_SESSION_ITEM_KEY_MAX_LENGTH,
)
from neuracore_types.nc_data import DataType, NCDataUnion
from neuracore_types.nc_data.nc_data import DataItemStats, NCData
from neuracore_types.qa.qa import RecordingQATag
from neuracore_types.timestamps import (
    TimestampUs,
    microseconds_field_from,
    seconds_from_microseconds,
)
from neuracore_types.utils.pydantic_to_ts import (
    REQUIRED_WITH_DEFAULT_FLAG,
    fix_required_with_defaults,
)
from neuracore_types.utils.recording_name_generator import generate_recording_name

EmbodimentDescription = dict[DataType, dict[int, str]]
CrossEmbodimentDescription = dict[str, EmbodimentDescription]

EmbodimentUnion = dict[DataType, list[str]]
CrossEmbodimentUnion = dict[str, EmbodimentUnion]

NAME_MAX_LENGTH = 60
NOTES_MAX_LENGTH = 1000

_RECORDING_TAGS: TypeAdapter[list[RecordingTag]] = TypeAdapter(list[RecordingTag])


class SynchronizedPoint(BaseModel):
    """Synchronized collection of all sensor data at a single time point.

    Represents a complete snapshot of robot state and sensor information
    at a specific timestamp. Used for creating temporally aligned datasets
    and ensuring consistent data relationships across different sensors.
    `timestamp_us` is the timestamp in integer microseconds. `timestamp` is the
    same instant in seconds, derived from `timestamp_us`.
    """

    timestamp: float = Field(
        default_factory=lambda: time.time(),
        allow_inf_nan=False,
        json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG,
    )
    timestamp_us: TimestampUs = microseconds_field_from("timestamp")
    robot_id: str | None = None
    data: dict[DataType, dict[str, NCDataUnion]] = Field(
        default_factory=dict, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )

    model_config = ConfigDict(json_schema_extra=fix_required_with_defaults)

    _derive_timestamp = model_validator(mode="after")(
        seconds_from_microseconds(("timestamp", "timestamp_us"))
    )

    def order(
        self, embodiment_description: EmbodimentDescription
    ) -> "SynchronizedPoint":
        """Return a new sync point ordered by indexed embodiment specification.

        The `embodiment_description` defines the exact set of `DataType` entries
        and per-type sensor names that must be present in this sync point.
        Ordering is determined by sorting each data type's integer indices in the
        embodiment description and then mapping those indices to sensor names.

        This method is strict by design to mirror the training data pipeline:
        the sync point and the embodiment description must describe the same
        information. Extra or missing data types raise an error. Extra or missing
        sensor names within a data type also raise an error.

        Uses `model_construct()` to skip validation for better performance,
        since this only reorders already validated data.

        Args:
            embodiment_description: Mapping of `DataType -> {index: sensor_name}`
                describing the exact names to include and their order.

        Returns:
            A new `SynchronizedPoint` with each data type's dictionary rebuilt in
            sorted index order from the embodiment description.

        Raises:
            ValueError: If the sync point and embodiment description do not have
                exactly matching data types or sensor names.
        """
        sync_point_data_types = set(self.data.keys())
        expected_data_types = set(embodiment_description.keys())
        if sync_point_data_types != expected_data_types:
            extra_data_types = sync_point_data_types - expected_data_types
            missing_data_types = expected_data_types - sync_point_data_types
            raise ValueError(
                "SynchronizedPoint data types must exactly match "
                "embodiment_description.\n"
                f"Extra data types in synchronized point: {extra_data_types}\n"
                f"Missing data types from synchronized point: {missing_data_types}\n"
            )

        for data_type, indexed_names in embodiment_description.items():
            sync_point_names = set(self.data[data_type].keys())
            expected_names = set(indexed_names.values())
            if sync_point_names != expected_names:
                extra_names = sync_point_names - expected_names
                missing_names = expected_names - sync_point_names
                raise ValueError(
                    f"SynchronizedPoint names for DataType {data_type} must exactly "
                    "match embodiment_description.\n"
                    f"Extra names in synchronized point: {extra_names}\n"
                    f"Missing names from synchronized point: {missing_names}\n"
                )

        return SynchronizedPoint.model_construct(
            timestamp=self.timestamp,
            robot_id=self.robot_id,
            data={
                data_type: {
                    indexed_names[index]: self.data[data_type][indexed_names[index]]
                    for index in sorted(indexed_names)
                }
                for data_type, indexed_names in embodiment_description.items()
            },
        )

    def __getitem__(self, key: DataType | str) -> dict[str, NCData]:
        """Get item by DataType or field name."""
        # If key is a DataType enum, access the nested data dict
        if isinstance(key, DataType):
            return self.data[key]
        # Otherwise, fall back to default Pydantic behavior for field names
        return super().__getitem__(key)

    def __setitem__(self, key: DataType | str, value: dict[str, NCData]) -> None:
        """Set item by DataType or field name."""
        # Same for setting
        if isinstance(key, DataType):
            self.data[key] = value
        else:
            super().__setitem__(key, value)


class SynchronizedEpisode(BaseModel):
    """Synchronized episode of time-ordered synchronized observations.

    Attributes:
        observations: Synchronized points in time order.
        start_time: Start of the episode in seconds, derived from
            start_timestamp_us.
        end_time: End of the episode in seconds, derived from end_timestamp_us.
        start_timestamp_us: Start of the episode in integer microseconds.
        end_timestamp_us: End of the episode in integer microseconds.
        robot_id: ID of the robot that recorded the episode.
    """

    observations: list[SynchronizedPoint]
    start_time: float = Field(allow_inf_nan=False)
    end_time: float = Field(allow_inf_nan=False)
    start_timestamp_us: TimestampUs = microseconds_field_from("start_time")
    end_timestamp_us: TimestampUs = microseconds_field_from("end_time")
    robot_id: str

    _derive_window = model_validator(mode="after")(
        seconds_from_microseconds(
            ("start_time", "start_timestamp_us"), ("end_time", "end_timestamp_us")
        )
    )

    def order(self, order_spec: EmbodimentDescription) -> "SynchronizedEpisode":
        """Return a new episode with observations ordered by index specification.

        Args:
            order_spec: Mapping of `DataType -> {index: sensor_name}` used to
                reorder every observation.

        Returns:
            New `SynchronizedEpisode` with each observation ordered according to
            the provided indexed embodiment description.
        """
        return SynchronizedEpisode(
            observations=[
                observation.order(order_spec) for observation in self.observations
            ],
            start_time=self.start_time,
            end_time=self.end_time,
            start_timestamp_us=self.start_timestamp_us,
            end_timestamp_us=self.end_timestamp_us,
            robot_id=self.robot_id,
        )


class EpisodeStatistics(BaseModel):
    """Description of a single episode with statistics and counts.

    Provides metadata about an individual episode including data statistics,
    sensor counts, and episode length for analysis and processing.
    """

    # Episode metadata
    episode_length: int = Field(default=0, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG)

    data: dict[DataType, dict[str, DataItemStats]] = Field(
        default_factory=dict, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )

    model_config = ConfigDict(json_schema_extra=fix_required_with_defaults)

    def get_data_types(self) -> list[DataType]:
        """Determine which data types are present in the recording.

        Analyzes the recording statistics to identify which data modalities
        contain actual data (non-zero lengths/counts).

        Returns:
            List of DataType enums representing the data modalities
            present in this recording.
        """
        return list(self.data.keys())


class RecordingMetadata(BaseModel):
    """Metadata details for a recording.

    Attributes:
        name: Name of the recording.
        notes: Optional notes about the recording.
        user_tags: Names of the tags that users gave the recording, in the order
            they were added. The names are normalized and unique.
        qa_tags: Tags that QA gave the recording, one per failure reason. Tags
            with a QAFailureReason come first, in the order of that enum.
        tags: The QA tags with a QAFailureReason, then the user tags. Input
            without user_tags and qa_tags is read from this list.
        tag_names: Names of the tags. Input values are ignored.
    """

    name: Annotated[str, StringConstraints(strip_whitespace=True)] = Field(
        default_factory=generate_recording_name,
        json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG,
        max_length=NAME_MAX_LENGTH,
        min_length=1,
    )
    notes: Annotated[str, StringConstraints(strip_whitespace=True)] = Field(
        default="",
        json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG,
        max_length=NOTES_MAX_LENGTH,
    )
    user_tags: list[str] = Field(
        default_factory=list, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    qa_tags: list[RecordingQATag] = Field(
        default_factory=list, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )

    model_config = ConfigDict(
        validate_assignment=True, json_schema_extra=fix_required_with_defaults
    )

    @model_validator(mode="before")
    @classmethod
    def _split_tags(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "user_tags" in data or "qa_tags" in data:
            return data
        if data.get("tags") is None:
            return data
        user_tags, qa_tags = split_recording_tags(
            _RECORDING_TAGS.validate_python(data["tags"])
        )
        return {**data, "user_tags": user_tags, "qa_tags": qa_tags}

    @field_validator("user_tags")
    @classmethod
    def _check_user_tags(cls, user_tags: list[str]) -> list[str]:
        return check_user_tag_names(user_tags)

    @field_validator("qa_tags")
    @classmethod
    def _sort_qa_tags(cls, qa_tags: list[RecordingQATag]) -> list[RecordingQATag]:
        return sort_qa_tags(qa_tags)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def tags(self) -> list[RecordingTag]:
        """The QA tags with a QAFailureReason, then the user tags."""
        return combine_recording_tags(self.user_tags, self.qa_tags)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def tag_names(self) -> list[str]:
        """Names of the tags, in tag order."""
        return [tag.name for tag in self.tags]


class Codec(str, Enum):
    """Codecs available for recorded camera video.

    Attributes:
        H264_LOSSLESS: Default. Lossless archive plus a small lossy preview.
        H264_MEDIUM: Lossy-only single libx264 CRF 23 video, used for both
            preview and training.
        H264_FAST: Lossy-only single libx264 CRF 23 video like H264_MEDIUM, but
            at the ``veryfast`` preset -- quicker to encode and smaller, at
            some cost to image fidelity.
    """

    H264_LOSSLESS = "h264_lossless"
    H264_MEDIUM = "h264_medium"
    H264_FAST = "h264_fast"


VIDEO_DATA_TYPES = (DataType.RGB_IMAGES, DataType.DEPTH_IMAGES)
# Modalities whose cache-file bytes are persisted on Recording.media_size_bytes.
MEDIA_DATA_TYPES = frozenset({
    DataType.RGB_IMAGES,
    DataType.DEPTH_IMAGES,
    DataType.POINT_CLOUDS,
})


class RecordingSourceType(str, Enum):
    """What a recording was started from."""

    ROBOT_INSTANCE = "robot_instance"
    IMPORT_SESSION = "import_session"


class RobotInstanceSource(BaseModel):
    """A recording of one connected instance of a robot.

    Attributes:
        instance: The robot instance that was recorded.
    """

    type: Literal[RecordingSourceType.ROBOT_INSTANCE] = Field(
        default=RecordingSourceType.ROBOT_INSTANCE,
        json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG,
    )
    instance: NonNegativeInt
    model_config = ConfigDict(json_schema_extra=fix_required_with_defaults)


class ImportSessionSource(BaseModel):
    """A recording imported from one item of a dataset import.

    Attributes:
        import_session_id: The import session that imported the item.
        item_key: The source item, unique within its import session and the
            same each time the import is resumed.
    """

    type: Literal[RecordingSourceType.IMPORT_SESSION] = Field(
        default=RecordingSourceType.IMPORT_SESSION,
        json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG,
    )
    import_session_id: str
    item_key: str = Field(min_length=1, max_length=IMPORT_SESSION_ITEM_KEY_MAX_LENGTH)
    model_config = ConfigDict(json_schema_extra=fix_required_with_defaults)


RecordingSource = Annotated[
    RobotInstanceSource | ImportSessionSource, Field(discriminator="type")
]
_RECORDING_SOURCE: TypeAdapter[RecordingSource] = TypeAdapter(RecordingSource)


def _recording_json_schema(json_schema: JsonDict) -> None:
    fix_required_with_defaults(json_schema)
    required = json_schema.get("required")
    if isinstance(required, list) and "instance" in required:
        required.remove("instance")


class Recording(BaseModel):
    """Represents a robot recording with flat storage.

    Attributes:
        id: Unique identifier for the recording
        robot_id: ID of the robot being recorded
        org_id: ID of the organization owning the recording
        created_by: ID of the user who created the recording
        created_at: Unix timestamp when recording started
        end_time: Unix timestamp when recording ended (if not active)
        metadata: Additional metadata about the recording
        total_bytes: Total size of all recorded data in bytes
        is_shared: Whether the recording is shared across organizations
        data_types: Set of data types recorded (e.g., joint positions, images)
        sensor_manifest: Sensor names recorded for each data type, captured at
            finalize. Lets synchronization locate every trace
            (recordings/{id}/{data_type}/{sensor}/trace.json) without listing the
            bucket. Empty for recordings finalized before this field existed.
        media_size_bytes: Byte count of the file training caches for each
            media sensor (RGB, depth, point cloud), keyed by data type and
            sensor name. RGB is the video training decodes. Point clouds are
            the sensor files other than trace.json. Depth is the lossless.bin
            archive. Used for training disk estimates. Empty for recordings
            finalized before this field existed or recordings with no media.
        deleted: Whether the recording has been deleted
        encoding: Codec used per sensor, nested under DataType, captured at
            finalize. Sensors under the same DataType may hold different
            codecs (e.g. after a mid-recording encoding change), so each
            camera's value is preserved rather than collapsed into one.
            Empty means either no camera data types or a recording
            predating the field. Non-empty must cover every camera data
            type present in data_types.
        start_timestamp_us: Start of the recording in integer microseconds on
            the data clock. None for recordings stored without it.
        end_timestamp_us: End of the recording in integer microseconds on the
            data clock. None for recordings stored without it or not ended.
        trace_json_size_bytes: Size in bytes of each sensor's trace.json,
            nested under DataType, captured at finalize. For video data types
            this is the frame metadata file only, not the video files. Lets
            synchronization size its work without listing the bucket. Empty
            for recordings finalized before this field existed.
        source: What the recording was started from: a robot instance or an
            item of an import session. A recording stored before this field
            existed is read with a robot instance source for its instance.
        instance: The instance of a robot instance source, None for an
            imported recording. Kept for clients that read it from before
            source existed; an imported recording leaves it out of its JSON so
            those clients read their default instead of failing validation.
    """

    id: str
    robot_id: str | None = None
    org_id: str
    created_by: str = Field(default="", json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG)
    start_time: float = Field(
        default_factory=lambda: datetime.now().timestamp(),
        json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG,
    )
    end_time: float | None = None
    start_timestamp_us: TimestampUs | None = None
    end_timestamp_us: TimestampUs | None = None
    metadata: RecordingMetadata = Field(
        default_factory=RecordingMetadata, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    total_bytes: int = Field(default=0, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG)
    is_shared: bool = Field(default=False, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG)
    data_types: set[DataType] = Field(
        default_factory=set, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    sensor_manifest: dict[DataType, list[str]] = Field(
        default_factory=dict, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    media_size_bytes: dict[DataType, dict[str, int]] = Field(
        default_factory=dict, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    deleted: bool = Field(default=False, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG)
    encoding: dict[DataType, dict[str, Codec]] = Field(
        default_factory=dict, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    trace_json_size_bytes: dict[DataType, dict[str, NonNegativeInt]] = Field(
        default_factory=dict, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    source: RecordingSource | None = None
    model_config = ConfigDict(json_schema_extra=_recording_json_schema)

    @model_validator(mode="before")
    @classmethod
    def _source_from_instance(cls, data: Any) -> Any:
        if not isinstance(data, dict) or "instance" not in data:
            return data
        data = dict(data)
        instance = data.pop("instance")
        if data.get("source") is None:
            if instance is not None:
                data["source"] = RobotInstanceSource(instance=instance)
            return data
        source = _RECORDING_SOURCE.validate_python(data["source"])
        if instance is None:
            return data
        if isinstance(source, ImportSessionSource):
            raise ValueError("an imported recording has no robot instance")
        if instance != source.instance:
            raise ValueError(
                f"instance {instance} does not match the source's "
                f"instance {source.instance}"
            )
        return data

    @computed_field  # type: ignore[prop-decorator]
    @property
    def instance(self) -> NonNegativeInt | None:
        """The recorded robot instance, or None for an imported recording."""
        if isinstance(self.source, RobotInstanceSource):
            return self.source.instance
        return None

    # Clients from before import sessions require instance and default it, so a
    # null would fail their validation of the recording. The return type is left
    # unannotated because an annotation replaces the model's serialization schema.
    @model_serializer(mode="wrap")
    def _leave_out_missing_instance(  # type: ignore[no-untyped-def]
        self, handler: SerializerFunctionWrapHandler
    ):
        data = handler(self)
        if data.get("instance", 0) is None:
            del data["instance"]
        return data

    @model_validator(mode="after")
    def _validate_trace_json_size_bytes_data_types(self) -> "Recording":
        """Ensure trace_json_size_bytes only references data types present."""
        unknown_data_types = set(self.trace_json_size_bytes) - self.data_types
        if unknown_data_types:
            raise ValueError(
                "Recording.trace_json_size_bytes has entries for data types not "
                f"present in data_types: {unknown_data_types}"
            )
        return self

    @model_validator(mode="after")
    def _validate_sensor_maps(self) -> "Recording":
        """Ensure encoding and media sizes only use valid data types."""
        unknown_data_types = set(self.encoding) - self.data_types
        if unknown_data_types:
            raise ValueError(
                "Recording.encoding has entries for data types not present in "
                f"data_types: {unknown_data_types}"
            )
        non_video_data_types = set(self.encoding) - set(VIDEO_DATA_TYPES)
        if non_video_data_types:
            raise ValueError(
                "Recording.encoding has entries for data types that are not "
                f"video: {non_video_data_types}"
            )
        if self.encoding:
            camera_data_types = self.data_types & set(VIDEO_DATA_TYPES)
            missing = camera_data_types - set(self.encoding)
            if missing:
                raise ValueError(
                    "Recording.encoding is populated but missing entries for "
                    f"camera data types: {missing}"
                )
        unknown_media_size_bytes = set(self.media_size_bytes) - self.data_types
        if unknown_media_size_bytes:
            raise ValueError(
                "Recording.media_size_bytes has entries for data types not present "
                f"in data_types: {unknown_media_size_bytes}"
            )
        non_media_data_types = set(self.media_size_bytes) - MEDIA_DATA_TYPES
        if non_media_data_types:
            raise ValueError(
                "Recording.media_size_bytes has entries for data types that are not "
                f"media data types: {non_media_data_types}"
            )
        return self


class PendingRecordingStatus(str, Enum):
    """Pending recording status.

    STARTED: recording in progress.
    UPLOADING: at least one trace has upload_progress between 0 and 99.
    UPLOADED: all traces are completely uploaded.
    """

    STARTED = "STARTED"
    UPLOADING = "UPLOADING"
    UPLOADED = "UPLOADED"


class PendingRecording(Recording):
    """Represents a pending recording.

    Attributes:
        saved_dataset_id: ID of the dataset where the recording is saved
        cancelled: Whether the pending recording has been soft-deleted
        status: Current status of the pending recording
        progress: Upload progress percentage (0-100)
        expected_trace_count: Number of traces expected (set by register_traces API)
        total_bytes: Total bytes expected across all traces (for progress bar)
    """

    saved_dataset_id: str | None = None
    cancelled: bool = Field(
        default=False,
        json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG,
    )
    status: PendingRecordingStatus = Field(
        default=PendingRecordingStatus.STARTED,
        json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG,
    )
    progress: int
    expected_trace_count: int = Field(
        default=0, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    total_bytes: int = Field(default=0, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG)
    model_config = ConfigDict(json_schema_extra=_recording_json_schema)
