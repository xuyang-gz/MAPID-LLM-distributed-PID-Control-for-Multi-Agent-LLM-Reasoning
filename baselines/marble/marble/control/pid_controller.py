"""
PID controller primitives for prompt-level control vectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _as_vector(values: Sequence[float]) -> List[float]:
    return [float(value) for value in values]


def _filled_vector(values: Sequence[float], dims: int, default: float) -> List[float]:
    if not values:
        return [default] * dims
    vector = _as_vector(values)
    if len(vector) == dims:
        return vector
    if len(vector) == 1:
        return vector * dims
    raise ValueError(f"Expected vector of length {dims}, got {len(vector)}.")


def _clip_vector(
    values: Sequence[float],
    mins: Sequence[float],
    maxs: Sequence[float],
) -> List[float]:
    return [
        min(max(float(value), float(min_value)), float(max_value))
        for value, min_value, max_value in zip(values, mins, maxs)
    ]


def _zero_vector(dims: int) -> List[float]:
    return [0.0] * dims


@dataclass
class PIDState:
    """
    Runtime PID state for one agent.
    """

    c: List[float]
    e_prev: List[float]
    e_int: List[float]
    kp: List[float]
    ki: List[float]
    kd: List[float]
    alpha: float
    c_min: List[float]
    c_max: List[float]
    u_min: List[float]
    u_max: List[float]
    anti_windup: bool = True
    derivative_ema: float = 0.0
    d_prev: List[float] = field(default_factory=list)
    control_dims: List[str] = field(default_factory=list)

    def copy(self) -> "PIDState":
        return PIDState(
            c=list(self.c),
            e_prev=list(self.e_prev),
            e_int=list(self.e_int),
            kp=list(self.kp),
            ki=list(self.ki),
            kd=list(self.kd),
            alpha=self.alpha,
            c_min=list(self.c_min),
            c_max=list(self.c_max),
            u_min=list(self.u_min),
            u_max=list(self.u_max),
            anti_windup=self.anti_windup,
            derivative_ema=self.derivative_ema,
            d_prev=list(self.d_prev),
            control_dims=list(self.control_dims),
        )


def compute_fused_error(
    local_score: float,
    target_score: float,
    neighbor_scores: Optional[Sequence[float]],
    alpha: float,
    dims: int,
    control_vector: Optional[Sequence[float]] = None,
    target_control_vector: Optional[Sequence[float]] = None,
    neighbor_control_vectors: Optional[Sequence[Sequence[float]]] = None,
    score_correction_scale: float = 0.0,
) -> List[float]:
    """
    Compute the fused error signal used by the PID layer.
    """

    bounded_alpha = min(max(float(alpha), 0.0), 1.0)
    local_score_value = float(local_score)
    target_score_value = float(target_score)

    score_err = target_score_value - local_score_value
    if neighbor_scores:
        neighbor_mean_score = sum(float(score) for score in neighbor_scores) / len(
            neighbor_scores
        )
    else:
        neighbor_mean_score = local_score_value
    coord_err = neighbor_mean_score - local_score_value
    fused_scalar = bounded_alpha * score_err + (1.0 - bounded_alpha) * coord_err

    if control_vector is None or target_control_vector is None:
        return [fused_scalar] * dims

    control_vector_list = _filled_vector(control_vector, dims, 0.0)
    target_control_vector_list = _filled_vector(target_control_vector, dims, 0.0)
    neighbor_control_means = _zero_vector(dims)

    if neighbor_control_vectors:
        for dim_index in range(dims):
            neighbor_control_means[dim_index] = sum(
                float(neighbor_vector[dim_index])
                for neighbor_vector in neighbor_control_vectors
            ) / len(neighbor_control_vectors)

    fused_error: List[float] = []
    for dim_index in range(dims):
        ref_err = (
            target_control_vector_list[dim_index] - control_vector_list[dim_index]
        )
        coord_control_err = (
            neighbor_control_means[dim_index] - control_vector_list[dim_index]
            if neighbor_control_vectors
            else 0.0
        )
        control_space_error = bounded_alpha * ref_err + (
            (1.0 - bounded_alpha) * coord_control_err
        )
        fused_error.append(
            control_space_error + (float(score_correction_scale) * fused_scalar)
        )
    return fused_error


class DistributedPIDController:
    """
    Vector-form distributed PID controller for agent-level prompt controls.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.control_dims = list(
            self.config.get(
                "control_dims",
                [
                    "reasoning_depth",
                    "critique_strength",
                    "tool_budget",
                    "response_strictness",
                ],
            )
        )
        self.dims = len(self.control_dims)

    def initialize_state(self, overrides: Optional[Dict[str, Any]] = None) -> PIDState:
        merged = dict(self.config)
        if overrides:
            merged.update(overrides)

        dims = len(merged.get("control_dims", self.control_dims))
        control_dims = list(merged.get("control_dims", self.control_dims))
        c_init = _filled_vector(merged.get("c_init", [0.5] * dims), dims, 0.5)

        return PIDState(
            c=c_init,
            e_prev=_filled_vector(merged.get("e_prev", []), dims, 0.0),
            e_int=_filled_vector(merged.get("e_int", []), dims, 0.0),
            kp=_filled_vector(merged.get("kp", [0.5]), dims, 0.5),
            ki=_filled_vector(merged.get("ki", [0.1]), dims, 0.1),
            kd=_filled_vector(merged.get("kd", [0.05]), dims, 0.05),
            alpha=float(merged.get("alpha", 0.6)),
            c_min=_filled_vector(merged.get("c_min", [0.1] * dims), dims, 0.1),
            c_max=_filled_vector(merged.get("c_max", [1.0] * dims), dims, 1.0),
            u_min=_filled_vector(merged.get("u_min", [-0.1] * dims), dims, -0.1),
            u_max=_filled_vector(merged.get("u_max", [0.1] * dims), dims, 0.1),
            anti_windup=bool(merged.get("anti_windup", True)),
            derivative_ema=float(merged.get("derivative_ema", 0.0)),
            d_prev=_filled_vector(merged.get("d_prev", []), dims, 0.0),
            control_dims=control_dims,
        )

    def step(
        self, state: PIDState, error_vec: Sequence[float]
    ) -> Tuple[PIDState, List[float]]:
        dims = len(state.c)
        error = _filled_vector(error_vec, dims, 0.0)

        candidate_e_int = [prev + current for prev, current in zip(state.e_int, error)]
        raw_derivative = [
            current - previous for current, previous in zip(error, state.e_prev)
        ]
        derivative = [
            (state.derivative_ema * previous)
            + ((1.0 - state.derivative_ema) * current)
            for previous, current in zip(state.d_prev, raw_derivative)
        ]

        raw_u = [
            (state.kp[index] * error[index])
            + (state.ki[index] * candidate_e_int[index])
            + (state.kd[index] * derivative[index])
            for index in range(dims)
        ]
        clipped_u = _clip_vector(raw_u, state.u_min, state.u_max)

        next_e_int = list(candidate_e_int)
        if state.anti_windup:
            next_e_int = [
                state.e_int[index]
                if raw_u[index] != clipped_u[index]
                else candidate_e_int[index]
                for index in range(dims)
            ]

        c_next = _clip_vector(
            [state.c[index] + clipped_u[index] for index in range(dims)],
            state.c_min,
            state.c_max,
        )

        next_state = state.copy()
        next_state.c = c_next
        next_state.e_prev = error
        next_state.e_int = next_e_int
        next_state.d_prev = derivative
        return next_state, clipped_u
