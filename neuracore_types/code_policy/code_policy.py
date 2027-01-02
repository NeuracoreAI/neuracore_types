"""Records for a job that compiles a dataset into a Python visuomotor policy."""

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field

from neuracore_types.nc_data import DataType
from neuracore_types.utils.pydantic_to_ts import (
    REQUIRED_WITH_DEFAULT_FLAG,
    fix_required_with_defaults,
)


class CodePolicyProvider(str, Enum):
    """A coding-agent provider the job can call."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    QWEN = "qwen"
    GROK = "grok"


class CodePolicyEffort(str, Enum):
    """How much a Claude or Grok model thinks while it writes a policy.

    Empty on a job means the model's own default.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class CodePolicyJobStatus(str, Enum):
    """Lifecycle of a code policy job."""

    QUEUED = "QUEUED"
    PREPARING = "PREPARING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    CANCELLING = "CANCELLING"


class CodePolicyCandidateReport(BaseModel):
    """How one generated program scored on the recordings held out of selection.

    Attributes:
        index: One-based candidate number. Playback lists this as the checkpoint.
        held_out_error: Mean squared action error on the held-out recordings.
            Empty when the candidate never produced a program that ran.
        error: Why the candidate was rejected, when it was.
    """

    index: int
    held_out_error: float | None = None
    error: str | None = None


class CodePolicyJob(BaseModel):
    """A code policy job, without the coding agent's API key.

    The key is written once into the organization secret store. This record
    keeps the secret's id so the worker can load it, and nothing that reads
    the job can read the key back.

    Attributes:
        id: The job id.
        name: The name given in the wizard.
        dataset_id: The dataset the policy is compiled from.
        created_by: The user who created the job.
        provider: Which coding agent wrote the program.
        model: The provider's model id.
        effort: Claude or Grok reasoning effort. Empty keeps the model's own
            default.
        candidate_count: How many independent coding-agent sessions the job runs.
        correction_rounds: Unused. Kept so jobs stored before the setting was
            removed still load.
        horizon: How many future action rows each prediction returns.
        frequency: Rate in Hz at which the demonstrations were synchronized.
        input_data_types: Observation streams the program may read.
        output_data_types: Action streams each predicted row contains.
        input_cross_embodiment_description: Per-robot sensor names for inputs.
        output_cross_embodiment_description: Per-robot sensor names for outputs.
        status: Where the job is in its lifecycle.
        cloud_compute_job_id: The compute job id, once the machine exists.
        zone: Where that machine runs.
        launch_time: When the job was created.
        start_time: When the machine was created.
        end_time: When the job reached a terminal status.
        selected_candidate: The candidate whose program was kept.
        candidates: One row per candidate, with its held-out action error.
        error: Why the job failed, when it did.
        deleted: Whether the job has been removed from the list.
        deleted_at: When it was removed.
    """

    id: str
    name: str
    dataset_id: str
    created_by: str
    provider: CodePolicyProvider
    model: str
    effort: CodePolicyEffort | None = None
    candidate_count: int
    correction_rounds: int = Field(
        default=1, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    horizon: int
    frequency: int = Field(default=50, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG)
    input_data_types: list[DataType]
    output_data_types: list[DataType]
    input_cross_embodiment_description: dict[str, dict[str, dict[str, str]]] = Field(
        default_factory=dict, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    output_cross_embodiment_description: dict[str, dict[str, dict[str, str]]] = Field(
        default_factory=dict, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    status: CodePolicyJobStatus
    cloud_compute_job_id: str | None = None
    zone: str | None = None
    launch_time: float
    start_time: float | None = None
    end_time: float | None = None
    selected_candidate: int | None = None
    candidates: list[CodePolicyCandidateReport] = Field(
        default_factory=list, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG
    )
    error: str | None = None
    deleted: bool = Field(default=False, json_schema_extra=REQUIRED_WITH_DEFAULT_FLAG)
    deleted_at: float | None = None

    model_config = ConfigDict(json_schema_extra=fix_required_with_defaults)


class CodePolicyJobRecord(CodePolicyJob):
    """The stored job, including the id of the secret that holds the API key."""

    api_key_secret_id: str
