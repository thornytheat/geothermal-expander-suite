"""Micro-batch gradient accumulation, L2 clipping, thermal decay, and generation fencing."""

from geothermal_expander.rotor_grad_step.contracts import (
    FencedStepError,
    GradientStepConfig,
    GradientStepOutcome,
    StagedMicroBatchSummary,
)
from geothermal_expander.rotor_grad_step.service import RotorGradientStepper

__all__ = [
    "FencedStepError",
    "GradientStepConfig",
    "GradientStepOutcome",
    "RotorGradientStepper",
    "StagedMicroBatchSummary",
]
