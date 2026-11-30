"""Unit tests for the integer coefficient export kernels.

The solver is cross-checked against an independent exhaustive brute force over
every legal ``(shift, A, B)`` combination on small reading intervals, which
proves the search neither invents an invalid encoding nor misses a valid one.
Larger intervals exercise the word-size and error-band behaviour directly.
"""

from __future__ import annotations

import random
from decimal import Decimal

import pytest

from app.quantize import (
    INT16_MAX,
    INT16_MIN,
    INT32_MAX,
    INT32_MIN,
    MAX_SHIFT,
    CoefficientEncoding,
    DecimalParseError,
    NoEncodingError,
    board_evaluate,
    find_encoding,
    measure_abs_error,
    parse_decimal,
    verify_encoding,
)

D = Decimal


def test_parse_decimal_accepts_plain_strings() -> None:
    assert parse_decimal("1.25", field="x") == D("1.25")
    assert parse_decimal(" -0.01 ", field="x") == D("-0.01")
    assert parse_decimal("0", field="x") == D("0")
    assert parse_decimal(".5", field="x") == D("0.5")


@pytest.mark.parametrize("bad", ["1e3", "NaN", "Infinity", "0x10", "1.2.3", "", "  "])
def test_parse_decimal_rejects_non_plain(bad: str) -> None:
    with pytest.raises(DecimalParseError):
        parse_decimal(bad, field="x")


def test_parse_decimal_rejects_overlong_input() -> None:
    with pytest.raises(DecimalParseError):
        parse_decimal("1" * 101, field="x")
    # Exactly at the cap is accepted.
    assert parse_decimal("1" * 100, field="x") == Decimal("1" * 100)


def test_exact_integer_model_encodes_with_zero_error() -> None:
    result = find_encoding(D("2"), D("3"), D("0"), 0, 100)
    encoding = result.encoding
    assert (encoding.a, encoding.b, encoding.shift) == (2, 3, 0)
    assert result.max_abs_error == D("0")
    verify_encoding(encoding, D("2"), D("3"), D("0"))
    for x in (0, 50, 100):
        assert board_evaluate(encoding, x) == 2 * x + 3


def test_negative_slope_and_negative_outputs() -> None:
    result = find_encoding(D("-2"), D("5"), D("0"), 0, 50)
    encoding = result.encoding
    verify_encoding(encoding, D("-2"), D("5"), D("0"))
    assert board_evaluate(encoding, 25) == -45
    assert board_evaluate(encoding, 50) == -95


def test_fractional_slope_uses_shift_and_meets_limit() -> None:
    result = find_encoding(D("1.5"), D("0.25"), D("0.6"), 0, 4095)
    encoding = result.encoding
    assert 0 <= encoding.shift <= MAX_SHIFT
    verify_encoding(encoding, D("1.5"), D("0.25"), D("0.6"))
    assert result.max_abs_error <= D("0.6")
    # The package word sizes are honoured.
    assert INT16_MIN <= encoding.a <= INT16_MAX
    assert INT32_MIN <= encoding.b <= INT32_MAX


def test_fractional_slope_uses_a_shift_for_resolution() -> None:
    # A quarter-step slope is represented exactly as A=1 with a 2-bit shift
    # rather than an integer A at shift 0.
    result = find_encoding(D("0.25"), D("0"), D("0.5"), 0, 100)
    encoding = result.encoding
    assert encoding.shift == 2
    assert encoding.a == 1
    verify_encoding(encoding, D("0.25"), D("0"), D("0.5"))


def test_tiny_slope_over_full_range_can_be_infeasible() -> None:
    # The slope mismatch accumulates across the whole 12-bit range: the model
    # reaches ~4.1, but no int16 fixed-point slope stays within a 0.5 band at
    # both ends, so the exhaustive search must report no encoding.
    with pytest.raises(NoEncodingError):
        find_encoding(D("0.001"), D("0"), D("0.5"), 0, 4095)


def test_half_integer_model_with_zero_limit_has_no_solution() -> None:
    # At every reading the model is a half-integer, so no integer output can
    # achieve zero absolute error.
    with pytest.raises(NoEncodingError):
        find_encoding(D("0.5"), D("0.5"), D("0"), 0, 10)


def test_fractional_model_with_zero_limit_over_contiguous_ints_has_no_solution() -> None:
    # Board outputs are integers; over a contiguous interval that includes x=1,
    # a fractional slope makes the model non-integral at some reading, so a zero
    # error limit is unsatisfiable at every shift.
    with pytest.raises(NoEncodingError):
        find_encoding(D("0.125"), D("0.25"), D("0"), 0, 8)


def test_slope_above_int16_range_has_no_solution() -> None:
    # slope 100000 needs A >= 100000 at shift 0; larger shifts only make the
    # ideal A bigger, so no int16 coefficient can ever represent it.
    with pytest.raises(NoEncodingError):
        find_encoding(D("100000"), D("0"), D("0.5"), 0, 4095)


def test_signed_32_overflow_is_rejected() -> None:
    with pytest.raises(NoEncodingError):
        find_encoding(D("1000000"), D("0"), D("0.5"), 0, 4095)


def test_single_point_interval() -> None:
    result = find_encoding(D("1.23456"), D("7.89"), D("0.5"), 100, 100)
    encoding = result.encoding
    assert encoding.reading_min == encoding.reading_max == 100
    verify_encoding(encoding, D("1.23456"), D("7.89"), D("0.5"))
    assert result.max_error_reading == 100


def test_reported_max_error_is_the_true_worst_case() -> None:
    result = find_encoding(D("1.5"), D("0.25"), D("0.6"), 0, 4095)
    encoding = result.encoding
    worst, worst_x = measure_abs_error(encoding, D("1.5"), D("0.25"))
    assert worst == result.max_abs_error
    assert worst_x == result.max_error_reading
    # Independently recompute the worst case over the whole interval.
    independent = max(
        abs(D(board_evaluate(encoding, x)) - (D("1.5") * D(x) + D("0.25")))
        for x in range(0, 4096)
    )
    assert independent == worst


def test_arithmetic_right_shift_floors_for_negatives() -> None:
    # accum = -37 at x=10; -37 >> 1 must equal floor(-18.5) = -19.
    encoding = CoefficientEncoding(0, 4095, a=-3, b=-7, shift=1)
    assert board_evaluate(encoding, 10) == -19


def test_board_evaluate_rejects_reading_outside_package_interval() -> None:
    encoding = CoefficientEncoding(0, 100, a=1, b=0, shift=0)
    with pytest.raises(ValueError, match="outside the package interval"):
        board_evaluate(encoding, 200)


def test_board_evaluate_rejects_multiply_accumulate_overflow() -> None:
    encoding = CoefficientEncoding(
        0, 4095, a=INT16_MAX, b=INT32_MAX, shift=0
    )
    with pytest.raises(ValueError, match="overflows signed 32 bits"):
        board_evaluate(encoding, 4095)


def test_invalid_intervals_are_rejected() -> None:
    with pytest.raises(ValueError):
        find_encoding(D("1"), D("0"), D("0.1"), -1, 10)
    with pytest.raises(ValueError):
        find_encoding(D("1"), D("0"), D("0.1"), 0, 4096)
    with pytest.raises(ValueError):
        find_encoding(D("1"), D("0"), D("0.1"), 10, 5)
    with pytest.raises(ValueError):
        find_encoding(D("1"), D("0"), D("-0.1"), 0, 5)


def _brute_force(
    slope: Decimal,
    intercept: Decimal,
    limit: Decimal,
    reading_min: int,
    reading_max: int,
) -> tuple[int, int, int] | None:
    """Exhaustive reference over every legal (shift, A, B) combination."""
    xs = list(range(reading_min, reading_max + 1))
    for shift in range(MAX_SHIFT + 1):
        scale = 1 << shift
        for a in range(INT16_MIN, INT16_MAX + 1):
            b_lower, b_upper = INT32_MIN, INT32_MAX
            for x in xs:
                model = slope * D(x) + intercept
                low = (model - limit).to_integral_value(rounding="ROUND_CEILING")
                high = (model + limit).to_integral_value(rounding="ROUND_FLOOR")
                if low > high:
                    b_lower, b_upper = 1, 0
                    break
                band_low = int(low) * scale
                band_high = (int(high) + 1) * scale - 1
                b_lower = max(b_lower, band_low - a * x)
                b_upper = min(b_upper, band_high - a * x)
            if b_lower <= b_upper and all(
                INT32_MIN <= a * x + b_lower <= INT32_MAX for x in xs
            ):
                return a, b_lower, shift
    return None


@pytest.mark.parametrize("seed", range(24))
def test_solver_matches_exhaustive_brute_force(seed: int) -> None:
    rng = random.Random(seed)
    slope = D(rng.randint(-30, 30)) + D(rng.randint(0, 99)) / 100
    intercept = D(rng.randint(-50, 50)) + D(rng.randint(0, 99)) / 100
    limit = D(rng.choice(["0", "0.1", "0.25", "0.5", "1", "0.05"]))
    reading_min = rng.randint(0, 5)
    reading_max = reading_min + rng.randint(0, 10)

    expected = _brute_force(
        slope, intercept, limit, reading_min, reading_max
    )
    if expected is None:
        with pytest.raises(NoEncodingError):
            find_encoding(
                slope, intercept, limit, reading_min, reading_max
            )
    else:
        result = find_encoding(
            slope, intercept, limit, reading_min, reading_max
        )
        encoding = result.encoding
        # The solver is free to pick any compliant triple; verify the one it
        # returned satisfies every hard constraint rather than matching B.
        verify_encoding(encoding, slope, intercept, limit)
        assert result.max_abs_error <= limit
