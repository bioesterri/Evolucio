"""Device-independent parameters for scientific analysis and experiment design."""

from dataclasses import dataclass


def positive_int(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


@dataclass(frozen=True, slots=True)
class AnalysisPolicy:
    window_steps: int = 100
    cohort_width_steps: int = 100
    bottleneck_fraction: float = 0.1

    def __post_init__(self) -> None:
        positive_int(self.window_steps, "window_steps")
        positive_int(self.cohort_width_steps, "cohort_width_steps")
        if isinstance(self.bottleneck_fraction, bool) or not 0 < self.bottleneck_fraction < 1:
            raise ValueError("bottleneck_fraction must be between zero and one")


DEFAULT_ANALYSIS_POLICY = AnalysisPolicy()
