from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence


def affine_level(
    value: float,
    *,
    c_min: float = 0.1,
    c_max: float = 1.0,
    level_min: int = 1,
    level_max: int = 10,
) -> int:
    """Clipped affine normalization from continuous controls to directive levels."""

    if c_max <= c_min:
        raise ValueError("c_max must be greater than c_min")
    ratio = (float(value) - c_min) / (c_max - c_min)
    import math
    raw = math.floor(level_min + ratio * (level_max - level_min) + 0.5)
    return int(max(level_min, min(level_max, raw)))


@dataclass(frozen=True)
class ControlDirective:
    name: str
    low_text: str
    high_text: str
    c_min: float = 0.1
    c_max: float = 1.0
    level_min: int = 1
    level_max: int = 10

    def render(self, value: float) -> str:
        level = affine_level(
            value,
            c_min=self.c_min,
            c_max=self.c_max,
            level_min=self.level_min,
            level_max=self.level_max,
        )
        if level <= (self.level_min + self.level_max) // 2:
            mode = self.low_text
        else:
            mode = self.high_text
        return f"{self.name}: level {level}/{self.level_max}; {mode}"


DEFAULT_DIRECTIVES = [
    ControlDirective(
        name="Reasoning depth",
        low_text="use concise step-by-step reasoning",
        high_text="expand the reasoning and explicitly verify fragile steps",
    ),
    ControlDirective(
        name="Verification strength",
        low_text="perform one targeted check before finalizing",
        high_text="perform strict self-critique and cross-check claims",
    ),
    ControlDirective(
        name="Evidence/citation strictness",
        low_text="cite or justify only the core claims",
        high_text="ground every nontrivial claim in evidence, tests, or derivation",
    ),
    ControlDirective(
        name="Cooperation intensity",
        low_text="briefly use neighbor outputs when helpful",
        high_text="actively reconcile neighbor outputs and resolve disagreements",
    ),
]


def render_directives(control_vector: Sequence[float], directives: Iterable[ControlDirective] | None = None) -> str:
    directive_list = list(directives or DEFAULT_DIRECTIVES)
    if len(control_vector) != len(directive_list):
        raise ValueError(f"Expected {len(directive_list)} control values, got {len(control_vector)}")
    lines = ["[MAPID-LLM prompt-control directives]"]
    lines.extend(d.render(float(v)) for d, v in zip(directive_list, control_vector))
    return "\n".join(lines)
