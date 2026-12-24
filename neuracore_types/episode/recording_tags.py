"""Tags that users and QA attach to a recording in a dataset."""

import re
import unicodedata
from enum import Enum

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    field_validator,
    model_validator,
)
from pydantic.config import JsonDict

from neuracore_types.qa.qa import (
    RECORDING_QA_FAILURE_REASON_DESCRIPTIONS,
    RecordingQAFailureReason,
    RecordingQAFinding,
    RecordingQATag,
)
from neuracore_types.utils.pydantic_to_ts import (
    REQUIRED_WITH_DEFAULT_FLAG,
    fix_required_with_defaults,
)

MAX_TAG_NAME_LENGTH = 50
FLAGGED_TAG_NAME = "flagged"

_WHITESPACE_RUN = re.compile(r"\s+")
_TAG_NAME_SEPARATOR = "-"
_FORBIDDEN_CHARACTERS = {","}
_CONTROL_CHARACTER_CATEGORY = "Cc"
_DUPLICATE_TAG_NAMES_MESSAGE = "Tag names of a recording must be unique"
_QA_TAG_NAMES = {reason.value for reason in RecordingQAFailureReason}
_QA_TAG_RANK = {
    reason.value: rank for rank, reason in enumerate(RecordingQAFailureReason)
}
_QA_TAG_DESCRIPTIONS = {
    reason.value: description
    for reason, description in RECORDING_QA_FAILURE_REASON_DESCRIPTIONS.items()
}


def is_qa_tag_name(name: str) -> bool:
    """Return whether a tag name is a QA tag name.

    QA tag names are RecordingQAFailureReason values. User tag names are lower case,
    so the two sets of names never meet.

    Args:
        name: Tag name.

    Returns:
        True when the name is a RecordingQAFailureReason value.
    """
    return name in _QA_TAG_NAMES


def normalize_user_tag_name(raw: str) -> str:
    """Return the normalized form of a user tag name.

    The name is stripped, made lower case, and each run of white space
    becomes one hyphen.

    Args:
        raw: Tag name as the user typed it.

    Returns:
        The normalized tag name.

    Raises:
        ValueError: If the normalized name is empty, longer than
            MAX_TAG_NAME_LENGTH, or holds a control character or a comma.
    """
    name = _WHITESPACE_RUN.sub(_TAG_NAME_SEPARATOR, raw.strip().lower())
    if not name:
        raise ValueError("Tag name must not be empty")
    if len(name) > MAX_TAG_NAME_LENGTH:
        raise ValueError(
            f"Tag name must be at most {MAX_TAG_NAME_LENGTH} characters long"
        )
    if any(
        character in _FORBIDDEN_CHARACTERS
        or unicodedata.category(character) == _CONTROL_CHARACTER_CATEGORY
        for character in name
    ):
        raise ValueError("Tag name must not hold a comma or a control character")
    return name


class RecordingTagSource(str, Enum):
    """Who wrote a recording tag.

    Attributes:
        USER: A user added the tag.
        QA: A QA check found a failure. Users cannot change these tags.
    """

    USER = "USER"
    QA = "QA"


class RecordingTag(BaseModel):
    """A tag on a recording in a dataset.

    A user tag has a lower case name and no findings. A QA tag is named
    after one RecordingQAFailureReason and holds the findings of that reason.

    Attributes:
        name: Name of the tag. It identifies the tag.
        source: Who wrote the tag.
        findings: QA findings behind the tag. Empty for a user tag.
    """

    name: str
    source: RecordingTagSource
    findings: list[RecordingQAFinding] = Field(
        default_factory=list, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )

    model_config = ConfigDict(frozen=True, json_schema_extra=fix_required_with_defaults)

    @model_validator(mode="after")
    def _check_source_rules(self) -> "RecordingTag":
        if self.source == RecordingTagSource.USER:
            self._check_user_tag()
        else:
            self._check_qa_tag()
        return self

    def _check_user_tag(self) -> None:
        if self.name != normalize_user_tag_name(self.name):
            raise ValueError(f"User tag name {self.name!r} is not normalized")
        if self.findings:
            raise ValueError("A user tag must not have findings")

    def _check_qa_tag(self) -> None:
        if not is_qa_tag_name(self.name):
            raise ValueError(f"QA tag name {self.name!r} is not a QA failure reason")
        if not self.findings:
            raise ValueError("A QA tag must have at least one finding")
        if any(finding.reason.value != self.name for finding in self.findings):
            raise ValueError(
                f"Every finding of QA tag {self.name} must have its reason"
            )


def _keep_only_ref(json_schema: JsonDict) -> None:
    """Remove the keys beside ``$ref`` from a property schema.

    The TypeScript generator makes a second copy of an enum for a ``$ref``
    that has other keys, such as the ``readOnly`` of a computed field.
    """
    for key in [key for key in json_schema if key != "$ref"]:
        del json_schema[key]


class RecordingTagCount(BaseModel):
    """Number of recordings that have a tag.

    Attributes:
        name: Name of the tag.
        recording_count: Number of recordings with the tag.
        source: Who writes tags of this name. Input values are ignored.
        description: Display text of a QA tag. None for a user tag.
    """

    name: str
    recording_count: int

    @computed_field(json_schema_extra=_keep_only_ref)  # type: ignore[prop-decorator]
    @property
    def source(self) -> RecordingTagSource:
        """Who writes tags of this name."""
        if is_qa_tag_name(self.name):
            return RecordingTagSource.QA
        return RecordingTagSource.USER

    @computed_field  # type: ignore[prop-decorator]
    @property
    def description(self) -> str | None:
        """Display text of a QA tag. None for a user tag."""
        return _QA_TAG_DESCRIPTIONS.get(self.name)


class RecordingTagRequest(BaseModel):
    """Request to add or remove a user tag.

    Attributes:
        name: Tag name. It is normalized on validation.
    """

    name: str

    @field_validator("name")
    @classmethod
    def _normalize_name(cls, name: str) -> str:
        return normalize_user_tag_name(name)


def recording_qa_tags_from_findings(
    findings: list[RecordingQAFinding],
) -> list[RecordingQATag]:
    """Group QA findings into one QA tag per failure reason.

    Args:
        findings: QA findings of one recording.

    Returns:
        The QA tags in RecordingQAFailureReason declaration order. Each tag
        keeps its findings in input order.
    """
    findings_by_reason: dict[RecordingQAFailureReason, list[RecordingQAFinding]] = {
        reason: [] for reason in RecordingQAFailureReason
    }
    for finding in findings:
        findings_by_reason[finding.reason].append(finding)
    return [
        RecordingQATag(reason=reason, findings=reason_findings)
        for reason, reason_findings in findings_by_reason.items()
        if reason_findings
    ]


def check_user_tag_names(names: list[str]) -> list[str]:
    """Return the user tag names of a recording if they are valid.

    Args:
        names: User tag names of one recording.

    Returns:
        The names in their given order.

    Raises:
        ValueError: If a name is not normalized or two names are the same.
    """
    for name in names:
        if name != normalize_user_tag_name(name):
            raise ValueError(f"User tag name {name!r} is not normalized")
    if len(names) != len(set(names)):
        raise ValueError(_DUPLICATE_TAG_NAMES_MESSAGE)
    return names


def sort_qa_tags(qa_tags: list[RecordingQATag]) -> list[RecordingQATag]:
    """Return the QA tags of a recording in RecordingQAFailureReason order.

    Args:
        qa_tags: QA tags of one recording.

    Returns:
        The tags in RecordingQAFailureReason declaration order.

    Raises:
        ValueError: If two tags have the same reason.
    """
    if len(qa_tags) != len({tag.reason for tag in qa_tags}):
        raise ValueError(_DUPLICATE_TAG_NAMES_MESSAGE)
    return sorted(qa_tags, key=lambda tag: _QA_TAG_RANK[tag.reason.value])


def combine_recording_tags(
    user_tags: list[str], qa_tags: list[RecordingQATag]
) -> list[RecordingTag]:
    """Return the tags of a recording as one list, with the QA tags first.

    Args:
        user_tags: User tag names of one recording.
        qa_tags: QA tags of one recording.

    Returns:
        One tag for each QA tag and each user tag name.
    """
    return [
        *(
            RecordingTag(
                name=tag.reason.value,
                source=RecordingTagSource.QA,
                findings=tag.findings,
            )
            for tag in qa_tags
        ),
        *(
            RecordingTag(name=name, source=RecordingTagSource.USER)
            for name in user_tags
        ),
    ]


def split_recording_tags(
    tags: list[RecordingTag],
) -> tuple[list[str], list[RecordingQATag]]:
    """Split the tags of a recording by who wrote them.

    Args:
        tags: Tags of one recording.

    Returns:
        The user tag names and the QA tags, each in their given order.
    """
    user_tags = [tag.name for tag in tags if tag.source == RecordingTagSource.USER]
    qa_tags = [
        RecordingQATag(reason=RecordingQAFailureReason(tag.name), findings=tag.findings)
        for tag in tags
        if tag.source == RecordingTagSource.QA
    ]
    return user_tags, qa_tags
