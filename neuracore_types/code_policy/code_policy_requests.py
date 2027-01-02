"""Requests and responses for the code policy API."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from neuracore_types.code_policy.code_policy import (
    CodePolicyCandidateReport,
    CodePolicyEffort,
    CodePolicyJobStatus,
    CodePolicyProvider,
)
from neuracore_types.nc_data import DataType
from neuracore_types.training.training import PolicyRolloutsResponse

MAX_CANDIDATES = 20
MAX_HORIZON = 64
ALLOWED_FREQUENCIES = frozenset(range(5, 101, 5))


class CodePolicyJobRequest(BaseModel):
    """What the wizard sends to start a code policy job.

    Attributes:
        name: Name for the job.
        dataset_id: Dataset the policy is compiled from.
        provider: Coding agent provider.
        model: The provider's model id.
        effort: Claude or Grok reasoning effort. Empty keeps the model's own
            default. OpenAI and Qwen ignore it.
        api_key: The provider key. Stored as an organization secret and never
            returned by a later read. Empty for Anthropic means the worker uses
            the Claude Code CLI login on the machine that runs the job. Empty
            for Grok means the Grok CLI login on that machine. A Grok key, when
            given, is passed to the CLI as ``XAI_API_KEY``. OpenAI and Qwen
            require a key.
        candidate_count: How many independent coding-agent sessions to run.
            At least one.
        horizon: Action rows each prediction returns. At least one.
        frequency: Synchronization rate in Hz. One of 5, 10, ..., 100.
        input_data_types: Observation streams. At least one.
        output_data_types: Action streams. At least one.
        input_cross_embodiment_description: Per-robot names of the input sensors.
        output_cross_embodiment_description: Per-robot names of the output sensors.
    """

    name: str = Field(min_length=1)
    dataset_id: str = Field(min_length=1)
    provider: CodePolicyProvider
    model: str = Field(min_length=1)
    effort: CodePolicyEffort | None = None
    api_key: str = ""
    candidate_count: int = Field(default=3, ge=1, le=MAX_CANDIDATES)
    horizon: int = Field(default=16, ge=1, le=MAX_HORIZON)
    frequency: int = 50
    input_data_types: list[DataType] = Field(min_length=1)
    output_data_types: list[DataType] = Field(min_length=1)
    input_cross_embodiment_description: dict[str, dict[str, dict[str, str]]] = Field(
        default_factory=dict
    )
    output_cross_embodiment_description: dict[str, dict[str, dict[str, str]]] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def _key_required_for_openai(self) -> "CodePolicyJobRequest":
        if self.frequency not in ALLOWED_FREQUENCIES:
            raise ValueError("Frequency must be from 5 to 100 Hz in steps of 5.")
        if (
            self.provider not in (CodePolicyProvider.ANTHROPIC, CodePolicyProvider.GROK)
            and not self.api_key
        ):
            raise ValueError("Enter the API key")
        return self


class InternalStartCodePolicyJobRequest(BaseModel):
    """Task payload that provisions the machine for a code policy job.

    Attributes:
        org_id: Organization the job belongs to.
        user_id: User the machine's API key is minted for.
        job_id: The job to start.
    """

    org_id: str
    user_id: str
    job_id: str


class CodePolicyFrame(BaseModel):
    """One timestep the coding agent and the scorer both see.

    Attributes:
        frame: Index of this timestep in the downsampled recording.
        inputs: Current sample, keyed by data type then sensor. A scalar is a
            one-element list.
        outputs: The following horizon of samples, in the same shape, with one
            list per future step.
        held_out: Whether this step is kept out of fitting. Set for the last
            fifth of a dataset that has one recording.
    """

    frame: int
    inputs: dict[str, dict[str, list[float]]]
    outputs: dict[str, dict[str, list[list[float]]]]
    held_out: bool = False


class CodePolicyRecording(BaseModel):
    """One recording reduced to the sensors the job selected.

    Attributes:
        recording_id: The recording.
        recording_name: Display name.
        robot_id: The robot the recording is of. Empty when it has none.
        frames: Downsampled timesteps that have a full horizon of outputs.
    """

    recording_id: str
    recording_name: str
    robot_id: str
    frames: list[CodePolicyFrame]


class CodePolicyEpisodes(BaseModel):
    """The demonstrations a code policy job compiles and scores.

    Attributes:
        recordings: Every recording the job could read, in list order. The job
            holds the last portion out while choosing a candidate.
    """

    recordings: list[CodePolicyRecording]


class CodePolicySource(BaseModel):
    """The program a finished job kept.

    Attributes:
        source: The Python source of the winning policy.
        fit_source: The fitting script that imports features from the policy.
        parameters: The fitted constants, as JSON text.
        fit_report: The seven checks and the worker's own numbers, as JSON text.
            A check may name figure files and numeric series.
        readme: The English account of goals, features, and limits.
        check_figures: Download URL of each saved figure, keyed by the path in
            the report. Empty when the checker saved none.
    """

    source: str
    fit_source: str = ""
    parameters: str = ""
    fit_report: str = ""
    readme: str = ""
    check_figures: dict[str, str] = Field(default_factory=dict)


class CodePolicyRolloutImage(BaseModel):
    """JPEG of one camera frame a saved rollout point saw.

    Attributes:
        recording_id: The recording the frame is in.
        frame: The sync point's frame index.
        camera: Camera name.
        jpeg: Base64-encoded JPEG bytes.
        epoch: The candidate that saw this frame. Zero keeps the older shared
            folder used before each candidate saved its own playback.
    """

    recording_id: str
    frame: int
    camera: str
    jpeg: str
    epoch: int = 0


class CodePolicyOutputRequest(BaseModel):
    """Model files the worker stores before the job finishes.

    Any field may be missing. An empty field does not remove a file that was
    stored earlier.

    Attributes:
        policy_source: The program written so far.
        fit_source: The fitting script.
        parameters: The fitted constants, as JSON text.
        fit_report: The checks, as JSON text.
        readme: The English account of goals, features, and limits.
        check_figures: PNG or JPEG bytes, base64, keyed by a checks/ path.
        candidate: Which candidate wrote these files. Empty stores them only
            as the job's current files.
        held_out_error: Held-out action error once that candidate was scored.
        error: Why that candidate was rejected, when it was.
    """

    policy_source: str | None = None
    fit_source: str | None = None
    parameters: str | None = None
    fit_report: str | None = None
    readme: str | None = None
    check_figures: dict[str, str] = Field(default_factory=dict)
    candidate: int | None = None
    held_out_error: float | None = None
    error: str | None = None


class CodePolicyCompleteRequest(BaseModel):
    """What the worker reports when generation finishes.

    Attributes:
        status: Completed or failed.
        error: Why the job failed, when it did.
        policy_source: The program that was kept.
        fit_source: The fitting script.
        parameters: The fitted constants, as JSON text.
        fit_report: The seven checks and the worker's own numbers, as JSON text.
        readme: The English account of goals, features, and limits.
        selected_candidate: Which candidate that program was.
        candidates: One row per attempt.
        rollouts: Open-loop predictions for each candidate that ran. The epoch
            is the candidate index.
        rollout_images: The RGB frame each saved point saw, one JPEG per camera.
        check_figures: PNG or JPEG bytes, base64, keyed by a checks/ path.
            Empty when the checker saved no image.
        programs: The files each scored candidate kept. Empty when the worker
            stored them as the candidates finished.
    """

    status: Literal[CodePolicyJobStatus.COMPLETED, CodePolicyJobStatus.FAILED]
    error: str | None = None
    policy_source: str | None = None
    fit_source: str | None = None
    parameters: str | None = None
    fit_report: str | None = None
    readme: str | None = None
    selected_candidate: int | None = None
    candidates: list[CodePolicyCandidateReport] = Field(default_factory=list)
    rollouts: list[PolicyRolloutsResponse] = Field(default_factory=list)
    rollout_images: list[CodePolicyRolloutImage] = Field(default_factory=list)
    check_figures: dict[str, str] = Field(default_factory=dict)
    programs: list[CodePolicyOutputRequest] = Field(default_factory=list)
