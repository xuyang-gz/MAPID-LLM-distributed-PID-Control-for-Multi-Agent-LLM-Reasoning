from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any, Tuple


def _clip(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass
class PIDState:
    prev_error: float = 0.0
    integral_error: float = 0.0
    ema_error: float | None = None


class PIDController:
    """Prompt-level PID controller for self-refine."""

    def __init__(
        self,
        mode: str = "pid",
        kp: float = 0.6,
        ki: float = 0.05,
        kd: float = 0.1,
        integral_clip: Tuple[float, float] = (-2.0, 2.0),
        output_clip: Tuple[float, float] = (-1.0, 1.0),
        use_ema_smoothing: bool = False,
        ema_alpha: float = 0.3,
        anti_windup: bool = True,
        control_bounds: Dict[str, Tuple[float, float]] | None = None,
    ) -> None:
        self.mode = mode.lower()
        if self.mode not in {"baseline", "p", "pi", "pid"}:
            raise ValueError(f"Unsupported mode: {mode}")

        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_clip = integral_clip
        self.output_clip = output_clip
        self.use_ema_smoothing = use_ema_smoothing
        self.ema_alpha = ema_alpha
        self.anti_windup = anti_windup
        self.control_bounds = control_bounds or {}
        self.state = PIDState()

    def reset(self) -> None:
        self.state = PIDState()

    def _control_delta_from_u(self, u: float, score_dict: Dict[str, Any]) -> Dict[str, float]:
        # Global coupling from scalar u (higher error -> stronger control).
        delta = {
            "critique_strength": 0.50 * u,
            "patch_scope": -0.25 * u,
            "edge_case_focus": 0.40 * u,
            "simplicity_bias": 0.20 * u,
            "consistency_strength": 0.20 * u,
            "test_alignment_focus": 0.50 * u,
        }

        # Heuristics from structured evaluator signals.
        complexity_penalty = float(score_dict.get("complexity_penalty", 0.0))
        duplication_penalty = float(score_dict.get("duplication_penalty", 0.0))
        syntax_valid = float(score_dict.get("syntax_valid", 0.0))

        if complexity_penalty > 0.30:
            delta["simplicity_bias"] += 0.15 * complexity_penalty
            delta["patch_scope"] -= 0.05
        if duplication_penalty > 0.20:
            delta["consistency_strength"] += 0.20 * duplication_penalty
        if syntax_valid < 1.0:
            delta["patch_scope"] -= 0.15
            delta["critique_strength"] += 0.10

        return delta

    def update(
        self,
        score_dict: Dict[str, Any],
        target_dict: Dict[str, Any],
        controls_before: Dict[str, float],
    ) -> Dict[str, Any]:
        y_t = float(score_dict.get("composite_score", 0.0))
        r_t = float(target_dict.get("composite_score", 1.0))
        error_raw = r_t - y_t

        if self.use_ema_smoothing:
            if self.state.ema_error is None:
                self.state.ema_error = error_raw
            else:
                self.state.ema_error = (
                    self.ema_alpha * error_raw + (1.0 - self.ema_alpha) * self.state.ema_error
                )
            error = float(self.state.ema_error)
        else:
            error = error_raw

        p_term = self.kp * error if self.mode in {"p", "pi", "pid"} else 0.0

        tentative_integral = self.state.integral_error + error
        tentative_integral = _clip(
            tentative_integral, float(self.integral_clip[0]), float(self.integral_clip[1])
        )
        i_term = self.ki * tentative_integral if self.mode in {"pi", "pid"} else 0.0

        error_delta = error - self.state.prev_error
        d_term = self.kd * error_delta if self.mode == "pid" else 0.0

        u_unsat = p_term + i_term + d_term
        u = _clip(u_unsat, float(self.output_clip[0]), float(self.output_clip[1]))

        # Anti-windup: integrate only if not saturating in the same direction.
        if self.mode in {"pi", "pid"}:
            if self.anti_windup and (u != u_unsat):
                sat_high = u >= self.output_clip[1] and error > 0
                sat_low = u <= self.output_clip[0] and error < 0
                if not (sat_high or sat_low):
                    self.state.integral_error = tentative_integral
            else:
                self.state.integral_error = tentative_integral

        controls_after = dict(controls_before)
        if self.mode != "baseline":
            delta = self._control_delta_from_u(u=u, score_dict=score_dict)
            for key, before in controls_before.items():
                bounded = self.control_bounds.get(key, (0.0, 1.0))
                updated = float(before) + float(delta.get(key, 0.0))
                controls_after[key] = _clip(updated, float(bounded[0]), float(bounded[1]))

        self.state.prev_error = error

        return {
            "error": error,
            "p_term": p_term,
            "i_term": i_term,
            "d_term": d_term,
            "u": u,
            "controls_before": dict(controls_before),
            "controls_after": controls_after,
        }

