"""Training request models."""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, field_validator

from neuracore_types.episode.episode import CrossEmbodimentDescription
from neuracore_types.hardware import GPUType
from neuracore_types.synchronization.synchronization import SynchronizationDetails


class TrainingJobRequest(BaseModel):
    """Request model for starting a training job.

    Attributes:
        dataset_id: Identifier of the dataset to use for training.
        name: Optional name for the training job.
        algorithm_id: Identifier of the training algorithm to use.
        algorithm_config: Configuration parameters for the training algorithm.
        frequency: Synchronization frequency in Hz.
        gpu_type: Type of GPU to use for training.
        num_gpus: Number of GPUs to use for training.
        input_cross_embodiment_description: The robust mapping of robot to input
            data types to names
        output_cross_embodiment_description: The robust mapping of robot to output
            data types to names
        resume_from_job_id: Identifier of a completed training job whose latest
            checkpoint this job continues from. None trains from scratch.
        wait_for_gpu: If True, queue the job even when no GPUs are free and keep
            retrying provisioning until capacity is available.
    """

    dataset_id: str
    name: str
    algorithm_id: str
    algorithm_config: dict[str, Any]
    gpu_type: GPUType
    num_gpus: int
    disk_size_gb: int = 500
    synchronization_details: SynchronizationDetails
    input_cross_embodiment_description: CrossEmbodimentDescription
    output_cross_embodiment_description: CrossEmbodimentDescription
    resume_from_job_id: str | None = None
    wait_for_gpu: bool = True


class LocalTrainingJobRequest(BaseModel):
    """Request model for a training job that runs on the user's own machine.

    No cloud machine starts. The training process that sends this request
    reports its metrics and its end to the job it creates.

    Attributes:
        dataset_id: Identifier of the dataset to use for training.
        name: Name for the training job.
        algorithm_id: Identifier of the training algorithm to use.
        algorithm_config: Configuration parameters for the training algorithm.
        synchronization_details: Details for dataset synchronization.
        input_cross_embodiment_description: The robust mapping of robot to input
            data types to names
        output_cross_embodiment_description: The robust mapping of robot to output
            data types to names
        idempotency_key: A UUID string, one for each training run. A retried
            registration with the same key gets the same job back. The model
            changes the value to the canonical lowercase form with hyphens.
    """

    dataset_id: str
    name: str
    algorithm_id: str
    algorithm_config: dict[str, Any]
    synchronization_details: SynchronizationDetails
    input_cross_embodiment_description: CrossEmbodimentDescription
    output_cross_embodiment_description: CrossEmbodimentDescription
    idempotency_key: str | None = None

    @field_validator("idempotency_key")
    @classmethod
    def normalize_idempotency_key(cls, v: str | None) -> str | None:
        """Refuse a key that is not a UUID and return its canonical form."""
        if v is None:
            return v
        return str(UUID(v))


class EstimateDiskSizeRequest(BaseModel):
    """Request model for estimating training VM disk size."""

    dataset_id: str
    algorithm_id: str | None = None
    input_cross_embodiment_description: CrossEmbodimentDescription | None = None
    output_cross_embodiment_description: CrossEmbodimentDescription | None = None
    epochs: int | None = None
    """Epochs this job will train after any checkpoint it continues from.

    Milestone checkpoints are kept for the whole run. None uses the training
    default. When ``resume_from_job_id`` is set, this count is added to that
    checkpoint's epoch.
    """
    resume_from_job_id: str | None = None
    """Job whose latest checkpoint is downloaded before training.

    The estimate keeps that file and numbers new checkpoints from its epoch.
    None trains from scratch.
    """


class EstimateDiskSizeResponse(BaseModel):
    """Response model for training VM disk size estimation."""

    disk_size_gb: int


class InternalStartTrainingJobRequest(BaseModel):
    """Request model for starting a training job.

    Attributes:
        org_id: The ID of the organization.
        user_id: The ID of the user.
        job_uuid: The UUID of the job.
        dataset_id: The ID of the dataset.
        synchronization_details: Details for dataset synchronization.
        job_name: The name of the job.
        algorithm_id: The ID of the algorithm to use.
        algorithm_config: Configuration parameters for the algorithm.
        gpu_type: The type of GPU to use for the job.
        num_gpus: The number of GPUs to allocate for the job.
        input_cross_embodiment_description: Mapping of robot to input data
            types to names
        output_cross_embodiment_description: Mapping of robot to output data
            types to names
        resume_from_job_id: Identifier of the training job whose checkpoint this
            job continues from, if any.
        resume_from_checkpoint: Name of the checkpoint file to continue from,
            resolved when the job was requested.
        wait_for_gpu: If True, keep re-queuing provisioning until GPUs are
            available instead of failing the job.
    """

    org_id: str
    user_id: str
    job_uuid: str
    dataset_id: str
    job_name: str
    algorithm_id: str
    algorithm_config: dict[str, Any]
    gpu_type: GPUType
    num_gpus: int
    disk_size_gb: int = 500
    synchronization_details: SynchronizationDetails
    input_cross_embodiment_description: CrossEmbodimentDescription
    output_cross_embodiment_description: CrossEmbodimentDescription
    resume_from_job_id: str | None = None
    resume_from_checkpoint: str | None = None
    wait_for_gpu: bool = True
