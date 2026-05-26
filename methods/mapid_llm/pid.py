from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

NumberSeq = Sequence[float]


def _as_list(values: Iterable[float], n: int | None = None, fill: float | None = None) -> list[float]:
    out = [float(v) for v in values]
    if n is not None:
        if len(out) == n:
            return out
        if len(out) == 1:
            return out * n
        if not out and fill is not None:
            return [float(fill)] * n
        raise ValueError(f"Expected vector length {n}, got {len(out)}")
    return out


def clip_vector(values: NumberSeq, low: NumberSeq, high: NumberSeq) -> list[float]:
    if not (len(values) == len(low) == len(high)):
        raise ValueError("values, low and high must have the same length")
    return [min(max(float(v), float(lo)), float(hi)) for v, lo, hi in zip(values, low, high)]


@dataclass(frozen=True)
class ControlBox:
    """Bounds for prompt-level controls c(t) and PID increments u(t)."""

    c_min: list[float]
    c_max: list[float]
    u_min: list[float]
    u_max: list[float]
    i_min: list[float]
    i_max: list[float]

    @classmethod
    def from_scalars(
        cls,
        dims: int,
        c_min: float = 0.1,
        c_max: float = 1.0,
        u_limit: float = 0.1,
        i_limit: float = 4.0,
    ) -> "ControlBox":
        return cls(
            c_min=[c_min] * dims,
            c_max=[c_max] * dims,
            u_min=[-abs(u_limit)] * dims,
            u_max=[abs(u_limit)] * dims,
            i_min=[-abs(i_limit)] * dims,
            i_max=[abs(i_limit)] * dims,
        )


@dataclass(frozen=True)
class PIDGains:
    """Diagonal PID gains used by MAPID-LLM."""

    kp: list[float]
    ki: list[float]
    kd: list[float]

    @classmethod
    def paper_default(cls) -> "PIDGains":
        # Representative gains from the paper appendix: diag values only.
        return cls(
            kp=[0.8, 0.5, 0.3, 0.2],
            ki=[0.3, 0.2, 0.1, 0.1],
            kd=[0.1, 0.08, 0.05, 0.05],
        )


@dataclass
class PIDState:
    """Runtime state for one agent's prompt-control loop."""

    c: list[float]
    e_prev: list[float]
    integral: list[float]
    derivative_prev: list[float] = field(default_factory=list)

    @classmethod
    def initialize(cls, c_init: NumberSeq) -> "PIDState":
        c = [float(x) for x in c_init]
        return cls(c=c, e_prev=[0.0] * len(c), integral=[0.0] * len(c), derivative_prev=[0.0] * len(c))


def fused_control_error(
    *,
    control: NumberSeq,
    reference_control: NumberSeq,
    neighbor_controls: Sequence[NumberSeq] | None = None,
    alpha: float = 0.6,
    weights: Sequence[float] | None = None,
) -> list[float]:
    """Compute Eq. (7): reference-tracking plus neighborhood-coordination error.

    The controller is intentionally kept in control space: `reference_control`,
    `control`, and each item in `neighbor_controls` are all prompt-control vectors.
    """

    c = [float(x) for x in control]
    r = _as_list(reference_control, n=len(c))
    a = min(max(float(alpha), 0.0), 1.0)
    ref_error = [r_i - c_i for r_i, c_i in zip(r, c)]

    if not neighbor_controls:
        coord_error = [0.0] * len(c)
    else:
        rows = [_as_list(row, n=len(c)) for row in neighbor_controls]
        if weights is None:
            weights = [1.0 / len(rows)] * len(rows)
        w = [float(x) for x in weights]
        s = sum(w)
        if s <= 0:
            raise ValueError("neighbor weights must sum to a positive value")
        w = [x / s for x in w]
        means = [sum(w_j * row[d] for w_j, row in zip(w, rows)) for d in range(len(c))]
        coord_error = [m_i - c_i for m_i, c_i in zip(means, c)]

    return [a * e_r + (1.0 - a) * e_c for e_r, e_c in zip(ref_error, coord_error)]


class DistributedPID:
    """Vector-form distributed PID prompt-control update.

    This implements the inference-time update used across the fused experiment
    package: anti-windup integral clipping, derivative term, saturated increment,
    and projected prompt-control bounds.
    """

    def __init__(
        self,
        gains: PIDGains,
        box: ControlBox,
        alpha: float = 0.6,
        derivative_ema: float = 0.0,
    ) -> None:
        dims = len(gains.kp)
        self.gains = PIDGains(
            kp=_as_list(gains.kp, dims),
            ki=_as_list(gains.ki, dims),
            kd=_as_list(gains.kd, dims),
        )
        self.box = ControlBox(
            c_min=_as_list(box.c_min, dims),
            c_max=_as_list(box.c_max, dims),
            u_min=_as_list(box.u_min, dims),
            u_max=_as_list(box.u_max, dims),
            i_min=_as_list(box.i_min, dims),
            i_max=_as_list(box.i_max, dims),
        )
        self.alpha = min(max(float(alpha), 0.0), 1.0)
        self.derivative_ema = min(max(float(derivative_ema), 0.0), 1.0)

    @property
    def dims(self) -> int:
        return len(self.gains.kp)

    def initialize_state(self, c_init: NumberSeq | None = None) -> PIDState:
        if c_init is None:
            c_init = [(lo + hi) / 2.0 for lo, hi in zip(self.box.c_min, self.box.c_max)]
        c = clip_vector(_as_list(c_init, self.dims), self.box.c_min, self.box.c_max)
        return PIDState.initialize(c)

    def step(
        self,
        state: PIDState,
        reference_control: NumberSeq,
        neighbor_controls: Sequence[NumberSeq] | None = None,
        weights: Sequence[float] | None = None,
    ) -> tuple[PIDState, dict[str, list[float]]]:
        if len(state.c) != self.dims:
            raise ValueError(f"state has {len(state.c)} dimensions; controller has {self.dims}")
        error = fused_control_error(
            control=state.c,
            reference_control=reference_control,
            neighbor_controls=neighbor_controls,
            alpha=self.alpha,
            weights=weights,
        )
        integral = clip_vector(
            [i + e for i, e in zip(state.integral, error)],
            self.box.i_min,
            self.box.i_max,
        )
        raw_derivative = [e - p for e, p in zip(error, state.e_prev)]
        derivative = [
            self.derivative_ema * prev + (1.0 - self.derivative_ema) * cur
            for prev, cur in zip(state.derivative_prev or [0.0] * self.dims, raw_derivative)
        ]
        u_raw = [
            self.gains.kp[d] * error[d]
            + self.gains.ki[d] * integral[d]
            + self.gains.kd[d] * derivative[d]
            for d in range(self.dims)
        ]
        u_sat = clip_vector(u_raw, self.box.u_min, self.box.u_max)
        c_next = clip_vector([c + u for c, u in zip(state.c, u_sat)], self.box.c_min, self.box.c_max)
        next_state = PIDState(c=c_next, e_prev=error, integral=integral, derivative_prev=derivative)
        trace = {
            "error": error,
            "integral": integral,
            "derivative": derivative,
            "u_raw": u_raw,
            "u_sat": u_sat,
            "c_before": list(state.c),
            "c_after": c_next,
        }
        return next_state, trace


def build_controller_from_config(config: Mapping[str, object]) -> DistributedPID:
    dims = int(config.get("dims", 4))
    gains_cfg = config.get("gains", {}) if isinstance(config.get("gains", {}), Mapping) else {}
    gains = PIDGains(
        kp=_as_list(gains_cfg.get("kp", [0.8, 0.5, 0.3, 0.2]), dims),
        ki=_as_list(gains_cfg.get("ki", [0.3, 0.2, 0.1, 0.1]), dims),
        kd=_as_list(gains_cfg.get("kd", [0.1, 0.08, 0.05, 0.05]), dims),
    )
    box_cfg = config.get("bounds", {}) if isinstance(config.get("bounds", {}), Mapping) else {}
    box = ControlBox(
        c_min=_as_list(box_cfg.get("c_min", [0.1] * dims), dims),
        c_max=_as_list(box_cfg.get("c_max", [1.0] * dims), dims),
        u_min=_as_list(box_cfg.get("u_min", [-0.1] * dims), dims),
        u_max=_as_list(box_cfg.get("u_max", [0.1] * dims), dims),
        i_min=_as_list(box_cfg.get("i_min", [-4.0] * dims), dims),
        i_max=_as_list(box_cfg.get("i_max", [4.0] * dims), dims),
    )
    return DistributedPID(
        gains=gains,
        box=box,
        alpha=float(config.get("alpha", 0.6)),
        derivative_ema=float(config.get("derivative_ema", 0.0)),
    )
