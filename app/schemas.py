"""Request/response schemas for the calibration drill API."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .quantize import (
    INT16_MAX,
    INT16_MIN,
    INT32_MAX,
    INT32_MIN,
    MAX_SHIFT,
    READING_MAX,
    READING_MIN,
    DecimalParseError,
    parse_decimal,
)

FP32_MAX = 3.4028234663852886e38

RoundOutcome = Literal[
    "applied",
    "discarded_overflow",
    "rolled_back_overflow",
    "skipped_budget",
]
Status = Literal[
    "updated",
    "updated_after_retry",
    "rolled_back_retry_budget",
    "rolled_back_overflow",
]
SegmentMode = Literal["reused", "recomputed"]


def _check_finite_float32(values: list[float], field: str) -> None:
    for value in values:
        if not math.isfinite(value):
            raise ValueError(f"{field} must contain only finite numbers")
        if abs(value) > FP32_MAX:
            raise ValueError(f"{field} contains a value outside the float32 range")


class CalibrationParameters(BaseModel):
    """The two calibration coefficients (or momentum buffers) of the model."""

    model_config = ConfigDict(extra="forbid")

    slope: float
    intercept: float

    @field_validator("slope", "intercept")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("value must be finite")
        if abs(value) > FP32_MAX:
            raise ValueError("value must fit in float32")
        return value

    def as_list(self) -> list[float]:
        return [float(self.slope), float(self.intercept)]


class SampleSegment(BaseModel):
    """One calibration sample segment: readings paired with target values."""

    model_config = ConfigDict(extra="forbid")

    readings: list[float] = Field(min_length=1)
    calibrations: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def _same_length(self) -> "SampleSegment":
        if len(self.readings) != len(self.calibrations):
            raise ValueError(
                "readings and calibrations of a segment must have equal length"
            )
        _check_finite_float32(self.readings, "readings")
        _check_finite_float32(self.calibrations, "calibrations")
        return self

    @property
    def points(self) -> int:
        return len(self.readings)


class SampleGroup(BaseModel):
    """The samples owned by one training process (one sensor side)."""

    model_config = ConfigDict(extra="forbid")

    process_id: str = Field(min_length=1, max_length=64)
    segments: list[SampleSegment] = Field(min_length=1)

    @field_validator("process_id")
    @classmethod
    def _clean_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("process_id must not be blank")
        if any(ch.isspace() for ch in cleaned):
            raise ValueError("process_id must not contain whitespace")
        return cleaned


class RetryLimits(BaseModel):
    """Budgets that bound what a retry round may reuse or recompute."""

    model_config = ConfigDict(extra="forbid")

    reuse_segment_limit: int = Field(
        ge=0,
        description="Max number of cached segments whose unscaled FP32 gradients "
        "may be carried across rounds.",
    )
    recompute_point_limit: int = Field(
        ge=0,
        description="Max number of reading points whose gradients may be "
        "recomputed during the retry.",
    )


REQUEST_EXAMPLE = {
    "processes": [
        {
            "process_id": "sensor-a",
            "segments": [
                {
                    "readings": [1.0, 2.0, 3.0, 4.0],
                    "calibrations": [2.1, 4.2, 5.9, 8.1],
                },
                {
                    "readings": [5.0, 6.0],
                    "calibrations": [10.2, 11.8],
                },
            ],
        },
        {
            "process_id": "sensor-b",
            "segments": [
                {
                    "readings": [1.5, 2.5, 3.5],
                    "calibrations": [3.0, 5.1, 6.8],
                },
            ],
        },
    ],
    "parameters": {"slope": 1.0, "intercept": 0.0},
    "momentum": {"slope": 0.0, "intercept": 0.0},
    "step": 12,
    "scale": 8.0,
}


class TrainingRequest(BaseModel):
    """A single mixed-precision training step, synchronized across two processes."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [REQUEST_EXAMPLE]},
    )

    processes: list[SampleGroup] = Field(
        min_length=2,
        max_length=2,
        description="Exactly two sample groups, one per training process.",
    )
    parameters: CalibrationParameters = Field(
        description="Current calibration parameters (slope, intercept)."
    )
    momentum: CalibrationParameters = Field(
        description="Current SGD momentum buffers (slope, intercept)."
    )
    step: int = Field(ge=0, description="Current global step number.")
    scale: float = Field(
        gt=0,
        description="Loss-scale factor applied before the FP16 cast.",
    )
    learning_rate: float = Field(default=0.01, gt=0)
    momentum_coefficient: float = Field(default=0.9, ge=0, lt=1)
    retry_limits: RetryLimits | None = Field(
        default=None,
        description="Optional per-request retry budgets; falls back to server "
        "configuration when omitted.",
    )

    @field_validator("scale")
    @classmethod
    def _scale_range(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0:
            raise ValueError("scale must be a positive finite number")
        if value < 1e-30 or value > 1e30:
            raise ValueError("scale must be between 1e-30 and 1e30")
        return value

    @model_validator(mode="after")
    def _distinct_processes(self) -> "TrainingRequest":
        ids = [group.process_id for group in self.processes]
        if len(set(ids)) != len(ids):
            raise ValueError("the two process_id values must be distinct")
        return self


class ProcessRoundReport(BaseModel):
    process_id: str
    worker_pid: int
    segment_count: int
    overflowed: bool
    overflow_components: list[str]
    reused_segments: list[int]
    recomputed_segments: list[int]
    recomputed_points: int


class RetainedSample(BaseModel):
    process_id: str
    segment_index: int
    points: int
    mode: SegmentMode


class RetryPlan(BaseModel):
    reused: list[RetainedSample]
    recomputed: list[RetainedSample]
    recomputed_points: int
    within_budgets: bool


class RetentionReport(BaseModel):
    reused: list[RetainedSample] = Field(default_factory=list)
    recomputed: list[RetainedSample] = Field(default_factory=list)
    reused_segments: int = 0
    recomputed_segments: int = 0
    recomputed_points: int = 0


class RoundReport(BaseModel):
    round: int
    scale: float
    executed: bool
    outcome: RoundOutcome
    overflowed: bool | None
    overflow_processes: list[str]
    discarded: bool
    processes: list[ProcessRoundReport]
    retention: RetentionReport
    planned: RetryPlan | None = None


class TrainingResult(BaseModel):
    status: Status
    step: int
    parameters: CalibrationParameters
    momentum: CalibrationParameters
    gradient: CalibrationParameters | None = Field(
        default=None,
        description="The unscaled, sample-averaged gradient that was applied.",
    )
    rounds: list[RoundReport]
    retention: RetentionReport = Field(
        description="Samples actually retained for the returned state. Empty "
        "when the original state was restored."
    )
    retry_limits: RetryLimits
    applied_round: int | None
    state_restored: bool


class HealthResponse(BaseModel):
    status: str
    fp16_max: float
    retry_limits: RetryLimits


# ---------------------------------------------------------------------------
# Integer coefficient export / board trial
# ---------------------------------------------------------------------------
def _decimal_field(field_name: str, *, non_negative: bool = False) -> classmethod:
    @field_validator(field_name)
    @classmethod
    def _validate(cls, value: str) -> str:
        try:
            decimal_value = parse_decimal(value, field=field_name)
        except DecimalParseError as exc:
            raise ValueError(str(exc)) from exc
        if non_negative and decimal_value < 0:
            raise ValueError(f"{field_name} must be zero or positive")
        return value.strip()

    return _validate  # type: ignore[return-value]


class CoefficientExportRequest(BaseModel):
    """Decimal model plus error budget and the reading interval to cover."""

    model_config = ConfigDict(extra="forbid")

    slope: str = Field(
        description="Original model slope as a plain decimal string, e.g. '1.25'."
    )
    intercept: str = Field(
        description="Original model intercept as a plain decimal string."
    )
    error_limit: str = Field(
        description="Maximum allowed absolute error, non-negative decimal string."
    )
    reading_min: int = Field(
        ge=READING_MIN,
        le=READING_MAX,
        description="Lower bound (inclusive) of the converter reading interval.",
    )
    reading_max: int = Field(
        ge=READING_MIN,
        le=READING_MAX,
        description="Upper bound (inclusive) of the converter reading interval.",
    )

    _slope_decimal = _decimal_field("slope")
    _intercept_decimal = _decimal_field("intercept")
    _limit_decimal = _decimal_field("error_limit", non_negative=True)

    @model_validator(mode="after")
    def _ordered_interval(self) -> "CoefficientExportRequest":
        if self.reading_min > self.reading_max:
            raise ValueError("reading_min must be <= reading_max")
        return self


class CoefficientPackage(BaseModel):
    """The deployable integer coefficient package sent to the control board."""

    model_config = ConfigDict(extra="forbid")

    reading_min: int = Field(ge=READING_MIN, le=READING_MAX)
    reading_max: int = Field(ge=READING_MIN, le=READING_MAX)
    a: int = Field(
        ge=INT16_MIN,
        le=INT16_MAX,
        description="Signed 16-bit multiply coefficient.",
    )
    b: int = Field(
        ge=INT32_MIN,
        le=INT32_MAX,
        description="Signed 32-bit additive term.",
    )
    shift: int = Field(
        ge=0,
        le=MAX_SHIFT,
        description="Arithmetic right-shift amount in bits (0..15).",
    )

    @model_validator(mode="after")
    def _ordered_interval(self) -> "CoefficientPackage":
        if self.reading_min > self.reading_max:
            raise ValueError("reading_min must be <= reading_max")
        return self


class CoefficientExportResponse(BaseModel):
    """A compliant package plus the achieved worst-case absolute error."""

    model_config = ConfigDict(extra="forbid")

    package: CoefficientPackage
    slope: str = Field(description="Echo of the requested decimal slope.")
    intercept: str = Field(description="Echo of the requested decimal intercept.")
    error_limit: str = Field(description="Echo of the requested error limit.")
    max_abs_error: str = Field(
        description="Largest absolute error actually achieved over the interval, "
        "as an exact decimal string."
    )
    max_error_reading: int = Field(
        ge=READING_MIN,
        le=READING_MAX,
        description="An integer reading at which max_abs_error is attained.",
    )


class CoefficientTrialRequest(BaseModel):
    """One on-board trial: a coefficient package and a single integer reading."""

    model_config = ConfigDict(extra="forbid")

    package: CoefficientPackage
    reading: int = Field(
        ge=READING_MIN,
        le=READING_MAX,
        description="Integer converter reading in the 0..4095 closed range.",
    )


class CoefficientTrialResponse(BaseModel):
    """Result of evaluating one reading with the board's integer rule."""

    model_config = ConfigDict(extra="forbid")

    reading: int
    accumulated: int = Field(
        ge=INT32_MIN,
        le=INT32_MAX,
        description="The signed 32-bit A*x + B value before shifting.",
    )
    shift: int
    output: int = Field(
        description="Board output: arithmetic right shift of accumulated."
    )
    within_package_interval: bool
