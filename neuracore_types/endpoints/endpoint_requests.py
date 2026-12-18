"""Endpoint request models for deploying models."""

from pydantic import BaseModel, Field, RootModel, model_validator

from neuracore_types.episode import EmbodimentDescription, SynchronizedPoint
from neuracore_types.training.training import GPUType


class DeploymentConfig(BaseModel):
    """Configuration for model deployment.

    Attributes:
        machine_type: Type of machine to use for deployment.
            If None, the backend will auto-determine based on gpu_type.
        gpu_type: Type of GPU to use for deployment.
        gpu_count: Number of GPUs to use for deployment.
    """

    machine_type: str | None = None
    gpu_type: GPUType | None = GPUType.NVIDIA_TESLA_T4
    gpu_count: int | None = 1


class DeploymentRequest(BaseModel):
    """Request model for deploying a model.

    Attributes:
        training_id: Identifier of the trained model to deploy.
        name: Optional name for the endpoint.
        ttl: Optional time-to-live in seconds for the endpoint.
        input_embodiment_description: Specification of the model input data
            order.
        output_embodiment_description: Specification of the model output data
            order.
        config: Deployment configuration parameters.
    """

    training_id: str
    name: str | None = None
    ttl: int | None = None
    input_embodiment_description: EmbodimentDescription
    output_embodiment_description: EmbodimentDescription
    config: DeploymentConfig = Field(default_factory=DeploymentConfig)


_SYNC_POINT_BODY_KEYS = frozenset({"timestamp", "timestamp_us", "robot_id", "data"})


class PredictBody(RootModel[list[SynchronizedPoint] | SynchronizedPoint]):
    """Predict request body: a window, or one SynchronizedPoint.

    A JSON array is the observation window, oldest first. One JSON object is
    the pre-window body. An object that is not a SynchronizedPoint is rejected.
    """

    @model_validator(mode="before")
    @classmethod
    def _reject_unrelated_object(cls, value: object) -> object:
        """Reject a JSON object that is not a SynchronizedPoint."""
        if isinstance(value, dict) and not _SYNC_POINT_BODY_KEYS.intersection(value):
            raise ValueError("Expected a SynchronizedPoint or a list of them.")
        return value
