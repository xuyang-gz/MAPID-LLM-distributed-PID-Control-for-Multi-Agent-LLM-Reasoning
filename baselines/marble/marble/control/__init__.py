"""
PID control utilities for prompt-level multi-agent feedback.
"""

from .control_adapter import ControlAdapter
from .distributed_reference_protocol import DistributedReferenceProtocol
from .pid_controller import PIDState, DistributedPIDController, compute_fused_error
from .pid_logger import PIDLogger
from .reference_message_logger import ReferenceMessageLogger
from .reference_tracker import ReferenceTracker

__all__ = [
    "ControlAdapter",
    "DistributedReferenceProtocol",
    "PIDState",
    "DistributedPIDController",
    "PIDLogger",
    "ReferenceMessageLogger",
    "ReferenceTracker",
    "compute_fused_error",
]
