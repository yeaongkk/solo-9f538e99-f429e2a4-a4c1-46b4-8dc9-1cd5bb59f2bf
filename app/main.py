"""FastAPI application exposing the mixed-precision calibration drill."""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from .mathcore import FP16_MAX
from .quantize import (
    CoefficientEncoding,
    NoEncodingError,
    board_evaluate,
    find_encoding,
    parse_decimal,
)
from .schemas import (
    CoefficientExportRequest,
    CoefficientExportResponse,
    CoefficientPackage,
    CoefficientTrialRequest,
    CoefficientTrialResponse,
    HealthResponse,
    RetryLimits,
    TrainingRequest,
    TrainingResult,
)
from .training import (
    DEFAULT_RECOMPUTE_POINT_LIMIT,
    DEFAULT_REUSE_SEGMENT_LIMIT,
    run_drill,
)
from .worker import WorkerFailure

app = FastAPI(
    title="Dual-Process Calibration Drill",
    version="1.1.0",
    description=(
        "Mixed-precision (FP32 compute, FP16 transport) training-step drill for "
        "two sensor calibration processes. Submit exactly two sample groups via "
        "POST /train; results report per-round overflow, retry budgets, and the "
        "samples actually retained. POST /coefficients/export converts a decimal "
        "linear model into an integer-only coefficient package for the control "
        "board, and POST /coefficients/trial replays the board's A*x+B then "
        "arithmetic-right-shift evaluation."
    ),
)


def limits_from_env() -> RetryLimits:
    """Server-side retry budgets, overridable through environment variables."""
    return RetryLimits(
        reuse_segment_limit=int(
            os.environ.get(
                "CALIBRATION_REUSE_SEGMENT_LIMIT", DEFAULT_REUSE_SEGMENT_LIMIT
            )
        ),
        recompute_point_limit=int(
            os.environ.get(
                "CALIBRATION_RECOMPUTE_POINT_LIMIT", DEFAULT_RECOMPUTE_POINT_LIMIT
            )
        ),
    )


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        fp16_max=FP16_MAX,
        retry_limits=limits_from_env(),
    )


@app.post(
    "/train",
    response_model=TrainingResult,
    summary="Run one synchronized mixed-precision training step",
)
def train(request: TrainingRequest) -> TrainingResult:
    try:
        return run_drill(request, limits_from_env())
    except WorkerFailure as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post(
    "/coefficients/export",
    response_model=CoefficientExportResponse,
    summary="Export a decimal model as an integer board coefficient package",
)
def export_coefficients(
    request: CoefficientExportRequest,
) -> CoefficientExportResponse:
    slope = parse_decimal(request.slope, field="slope")
    intercept = parse_decimal(request.intercept, field="intercept")
    error_limit = parse_decimal(request.error_limit, field="error_limit")
    try:
        result = find_encoding(
            slope=slope,
            intercept=intercept,
            limit=error_limit,
            reading_min=request.reading_min,
            reading_max=request.reading_max,
        )
    except NoEncodingError as exc:
        # No compliant encoding exists: report the failure and emit no package.
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    encoding = result.encoding
    return CoefficientExportResponse(
        package=CoefficientPackage(
            reading_min=encoding.reading_min,
            reading_max=encoding.reading_max,
            a=encoding.a,
            b=encoding.b,
            shift=encoding.shift,
        ),
        slope=request.slope,
        intercept=request.intercept,
        error_limit=request.error_limit,
        max_abs_error=format(result.max_abs_error, "f"),
        max_error_reading=result.max_error_reading,
    )


@app.post(
    "/coefficients/trial",
    response_model=CoefficientTrialResponse,
    summary="Evaluate one reading with the board's integer arithmetic rule",
)
def trial_coefficients(
    request: CoefficientTrialRequest,
) -> CoefficientTrialResponse:
    package = request.package
    encoding = CoefficientEncoding(
        reading_min=package.reading_min,
        reading_max=package.reading_max,
        a=package.a,
        b=package.b,
        shift=package.shift,
    )
    reading = request.reading
    try:
        output = board_evaluate(encoding, reading)
    except ValueError as exc:
        # Out-of-interval reading or signed-32-bit multiply-accumulate overflow.
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return CoefficientTrialResponse(
        reading=reading,
        accumulated=encoding.a * reading + encoding.b,
        shift=encoding.shift,
        output=output,
        within_package_interval=(
            package.reading_min <= reading <= package.reading_max
        ),
    )


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> str:
    return _INDEX_HTML


_INDEX_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8"><title>Calibration drill</title></head>
<body style="font-family: system-ui, sans-serif; max-width: 46rem; margin: 2rem auto;">
  <h1>Dual-process calibration drill</h1>
  <p>POST a JSON body with exactly two <code>processes</code> (sample groups), each
  holding equal-length <code>readings</code> and <code>calibrations</code> per
  segment, plus the current <code>parameters</code>, <code>momentum</code>,
  <code>step</code>, and loss <code>scale</code>.</p>
  <p>The integer-only control board path takes decimal
  <code>slope</code>/<code>intercept</code>, an absolute error limit and a
  0..4095 reading interval at <code>POST /coefficients/export</code>, returning a
  package with signed-16 <code>a</code>, signed-32 <code>b</code> and a 0..15
  <code>shift</code>; replay one reading at <code>POST /coefficients/trial</code>,
  which computes <code>A*x+B</code> then an arithmetic right shift.</p>
  <p>Interactive docs: <a href="/docs">/docs</a> · Health: <a href="/health">/health</a></p>
</body>
</html>
"""
