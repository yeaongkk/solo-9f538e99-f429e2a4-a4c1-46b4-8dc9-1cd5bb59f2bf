"""Integer-only coefficient export for the on-board linear model.

The control board has no floating-point unit.  It evaluates a calibrated
linear model ``y = slope * x + intercept`` entirely with integer arithmetic::

    n = A * x + B            # signed 32-bit multiply-accumulate
    y = n >> s               # arithmetic (signed) right shift

where ``A`` is a signed 16-bit coefficient, ``B`` is a signed 32-bit term and
``s`` is a 0..15 bit shift.  This module searches for one compliant encoding
``(A, B, s)`` of a decimal model over a closed integer reading interval, using
exact :mod:`decimal` arithmetic so that no float rounding can sneak into the
decision.

Two hard constraints are enforced for every integer reading in the interval:

* the multiply-accumulate ``A*x + B`` stays inside the signed 32-bit range;
* the board output ``(A*x + B) >> s`` differs from the original decimal model
  by no more than the requested absolute error limit.

The search is exhaustive: if it reports no encoding, no ``(A, B, s)`` triple
within the board's word sizes can satisfy both constraints.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, getcontext
from typing import Sequence

# Board word sizes.
INT16_MIN = -(1 << 15)
INT16_MAX = (1 << 15) - 1
INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1
MAX_SHIFT = 15
READING_MIN = 0
READING_MAX = 4095

# Plain base-10 decimals only: an optional sign, digits, and an optional
# fractional part.  Exponents, "NaN" and "Infinity" are refused.
_DECIMAL_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)$")

# Calibration coefficients never need hundreds of digits; cap the input so an
# adversarial payload cannot force arbitrarily expensive exact arithmetic.
_MAX_DECIMAL_DIGITS = 100

# A floor on the working precision; it is raised further for long inputs.
_BASE_PRECISION = 60
getcontext().prec = _BASE_PRECISION


class NoEncodingError(ValueError):
    """Raised when no board encoding satisfies the requested constraints."""


class DecimalParseError(ValueError):
    """Raised when a field that must be a decimal string is not one."""


@dataclass(frozen=True)
class CoefficientEncoding:
    """One deployable board encoding plus the reading interval it covers."""

    reading_min: int
    reading_max: int
    a: int
    b: int
    shift: int


@dataclass(frozen=True)
class ExportResult:
    """An encoding together with its achieved worst-case error."""

    encoding: CoefficientEncoding
    max_abs_error: Decimal
    max_error_reading: int


def parse_decimal(value: str, *, field: str) -> Decimal:
    """Parse a plain base-10 decimal string or raise :class:`DecimalParseError`."""
    if not isinstance(value, str):
        raise DecimalParseError(f"{field} must be a decimal string")
    text = value.strip()
    if not _DECIMAL_RE.fullmatch(text):
        raise DecimalParseError(
            f"{field} must be a plain decimal string, e.g. '1.25' or '-0.01'"
        )
    significant = text.lstrip("+-").replace(".", "")
    if len(significant) > _MAX_DECIMAL_DIGITS:
        raise DecimalParseError(
            f"{field} has too many digits (at most {_MAX_DECIMAL_DIGITS})"
        )
    # Keep exact arithmetic regardless of how many digits the caller sent.
    getcontext().prec = max(_BASE_PRECISION, len(text) + _BASE_PRECISION)
    return Decimal(text)


def _ceil_div(numerator: int, denominator: int) -> int:
    """Ceiling of ``numerator / denominator`` for a positive denominator."""
    return -((-numerator) // denominator)


def _feasible_bands(
    xs: Sequence[int],
    slope: Decimal,
    intercept: Decimal,
    limit: Decimal,
    shift: int,
) -> list[tuple[int, int]] | None:
    """Integer band ``[L(x), U(x)]`` of allowed ``A*x + B`` values per reading.

    ``floor(n / 2^s)`` is the board output, so the error constraint is::

        m(x) - limit <= floor(n / 2^s) <= m(x) + limit

    which is equivalent to ``2^s * ceil(m - limit) <= n <= 2^s * (floor(m + limit) + 1) - 1``.
    Returns ``None`` when a reading already has no representable output.
    """
    scale = 1 << shift
    bands: list[tuple[int, int]] = []
    for x in xs:
        model = slope * Decimal(x) + intercept
        low = (model - limit).to_integral_value(rounding="ROUND_CEILING")
        high = (model + limit).to_integral_value(rounding="ROUND_FLOOR")
        if low > high:
            return None
        lower = int(low) * scale
        upper = (int(high) + 1) * scale - 1
        bands.append((lower, upper))
    return bands


def _candidate_a_order(
    ideal_a: Decimal, lower: int, upper: int
) -> Sequence[int]:
    """Int16 ``A`` values in ``[lower, upper]``, nearest the ideal slope first.

    The ideal fixed-point slope is ``slope * 2**shift``; walking outward from
    its rounded value finds a compliant coefficient quickly when one exists.
    """
    center = int(ideal_a.to_integral_value(rounding="ROUND_HALF_EVEN"))
    center = min(max(center, lower), upper)
    yield center
    for delta in range(1, (upper - lower) + 1):
        below = center - delta
        above = center + delta
        if below >= lower:
            yield below
        if above <= upper:
            yield above


def _search_for_shift(
    xs: Sequence[int],
    bands: Sequence[tuple[int, int]],
    slope: Decimal,
    shift: int,
) -> CoefficientEncoding | None:
    """Search one fixed shift for compliant integer ``(A, B)``.

    For each candidate ``A`` the simultaneous bands admit a ``B`` exactly when
    ``max_x (L(x) - A*x) <= min_x (U(x) - A*x)``.  Both extrema are checked
    over every reading, so the 32-bit multiply-accumulate constraint is part of
    the feasibility test rather than a post-hoc filter.
    """
    x_lo, x_hi = xs[0], xs[-1]

    # Pairwise feasibility of B for two readings i<j, d = x_j - x_i:
    #   L_i - A*x_i <= U_j - A*x_j  ->  A <= floor((U_j - L_i) / d)
    #   L_j - A*x_j <= U_i - A*x_i  ->  A >= ceil((L_j - U_i) / d)
    # Every band pair therefore contributes one lower and one upper bound on A;
    # the valid window is their intersection, also clipped to the int16 word.
    if x_lo == x_hi:
        a_lower, a_upper = INT16_MIN, INT16_MAX
    else:
        a_lower = INT16_MIN
        a_upper = INT16_MAX

        def apply_pair(i: int, j: int) -> None:
            nonlocal a_lower, a_upper
            lower_i, upper_i = bands[i]
            lower_j, upper_j = bands[j]
            distance = xs[j] - xs[i]
            a_lower = max(a_lower, _ceil_div(lower_j - upper_i, distance))
            a_upper = min(a_upper, (upper_j - lower_i) // distance)

        apply_pair(0, len(xs) - 1)
        # Interior bands are bounded against both interval endpoints.
        for k in range(1, len(xs) - 1):
            apply_pair(0, k)
            apply_pair(k, len(xs) - 1)
        if a_lower > a_upper:
            return None

    ideal_a = slope * Decimal(1 << shift)
    for a in _candidate_a_order(ideal_a, a_lower, a_upper):
        b_lower = INT32_MIN
        b_upper = INT32_MAX
        for x, (lower, upper) in zip(xs, bands):
            b_lower = max(b_lower, lower - a * x)
            b_upper = min(b_upper, upper - a * x)
            if b_lower > b_upper:
                break
        if b_lower <= b_upper:
            return CoefficientEncoding(
                reading_min=x_lo,
                reading_max=x_hi,
                a=a,
                # The lowest feasible B keeps every product sum as small as
                # possible in magnitude, leaving the most headroom on the board.
                b=b_lower,
                shift=shift,
            )
    return None


def find_encoding(
    slope: Decimal,
    intercept: Decimal,
    limit: Decimal,
    reading_min: int,
    reading_max: int,
) -> ExportResult:
    """Return a compliant board encoding or raise :class:`NoEncodingError`.

    Shifts are tried from 0 upward and ``A`` values outward from the ideal
    scaled slope, so the result is deterministic.  The returned encoding is
    re-verified across every reading before it is handed back, and the actual
    worst-case absolute error (with one reading attaining it) is reported.
    """
    _validate_interval(reading_min, reading_max)
    if limit < 0:
        raise ValueError("error_limit must be non-negative")

    xs = list(range(reading_min, reading_max + 1))

    for shift in range(MAX_SHIFT + 1):
        bands = _feasible_bands(xs, slope, intercept, limit, shift)
        if bands is None:
            continue
        encoding = _search_for_shift(xs, bands, slope, shift)
        if encoding is not None:
            verify_encoding(encoding, slope, intercept, limit)
            max_error, worst_x = measure_abs_error(encoding, slope, intercept)
            return ExportResult(
                encoding=encoding,
                max_abs_error=max_error,
                max_error_reading=worst_x,
            )

    raise NoEncodingError(
        "no compliant board encoding (A int16, B int32, shift 0..15) satisfies "
        "the error limit without a signed-32-bit multiply-accumulate overflow"
    )


def verify_encoding(
    encoding: CoefficientEncoding,
    slope: Decimal,
    intercept: Decimal,
    limit: Decimal,
) -> None:
    """Re-check every hard constraint; raise on the first violation."""
    if not INT16_MIN <= encoding.a <= INT16_MAX:
        raise NoEncodingError("A is outside the signed 16-bit range")
    if not INT32_MIN <= encoding.b <= INT32_MAX:
        raise NoEncodingError("B is outside the signed 32-bit range")
    if not 0 <= encoding.shift <= MAX_SHIFT:
        raise NoEncodingError("shift must be between 0 and 15")
    _validate_interval(encoding.reading_min, encoding.reading_max)

    for x in range(encoding.reading_min, encoding.reading_max + 1):
        accumulated = _accumulate(encoding, x)
        if not INT32_MIN <= accumulated <= INT32_MAX:
            raise NoEncodingError(
                f"A*x + B overflows signed 32 bits at reading {x}"
            )
        model = slope * Decimal(x) + intercept
        error = abs(Decimal(board_evaluate(encoding, x)) - model)
        if error > limit:
            raise NoEncodingError(
                f"absolute error {error} exceeds the limit {limit} at reading {x}"
            )


def measure_abs_error(
    encoding: CoefficientEncoding, slope: Decimal, intercept: Decimal
) -> tuple[Decimal, int]:
    """Return ``(max absolute error, one reading attaining it)`` over the interval."""
    worst_error: Decimal | None = None
    worst_x = encoding.reading_min
    for x in range(encoding.reading_min, encoding.reading_max + 1):
        model = slope * Decimal(x) + intercept
        error = abs(Decimal(board_evaluate(encoding, x)) - model)
        if worst_error is None or error > worst_error:
            worst_error = error
            worst_x = x
    assert worst_error is not None
    return worst_error, worst_x


def _validate_interval(reading_min: int, reading_max: int) -> None:
    if not isinstance(reading_min, int) or isinstance(reading_min, bool):
        raise ValueError("reading_min must be an integer")
    if not isinstance(reading_max, int) or isinstance(reading_max, bool):
        raise ValueError("reading_max must be an integer")
    if not READING_MIN <= reading_min <= READING_MAX:
        raise ValueError(
            f"reading_min must be within [{READING_MIN}, {READING_MAX}]"
        )
    if not READING_MIN <= reading_max <= READING_MAX:
        raise ValueError(
            f"reading_max must be within [{READING_MIN}, {READING_MAX}]"
        )
    if reading_min > reading_max:
        raise ValueError("reading_min must be <= reading_max")


def _accumulate(encoding: CoefficientEncoding, reading: int) -> int:
    """The board's signed 32-bit multiply-accumulate ``A*x + B``."""
    return encoding.a * reading + encoding.b


def board_evaluate(encoding: CoefficientEncoding, reading: int) -> int:
    """Apply the on-board rule: range check, accumulate, arithmetic right shift.

    Raises :class:`ValueError` for a reading outside the package interval or a
    multiply-accumulate result outside the signed 32-bit range, mirroring the
    firmware's own fault behaviour.
    """
    if not isinstance(reading, int) or isinstance(reading, bool):
        raise ValueError("reading must be an integer")
    if not READING_MIN <= reading <= READING_MAX:
        raise ValueError(
            f"reading {reading} is outside the converter range "
            f"[{READING_MIN}, {READING_MAX}]"
        )
    if not encoding.reading_min <= reading <= encoding.reading_max:
        raise ValueError(
            f"reading {reading} is outside the package interval "
            f"[{encoding.reading_min}, {encoding.reading_max}]"
        )
    accumulated = _accumulate(encoding, reading)
    if not INT32_MIN <= accumulated <= INT32_MAX:
        raise ValueError(
            f"A*x + B = {accumulated} overflows signed 32 bits at reading {reading}"
        )
    # Python's >> on a negative int is an arithmetic (floor) right shift,
    # matching the signed shift the control board performs.
    return accumulated >> encoding.shift
