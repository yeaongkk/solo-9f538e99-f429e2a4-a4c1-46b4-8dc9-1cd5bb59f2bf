"""End-to-end API tests for the integer coefficient export and trial routes."""

from __future__ import annotations

from decimal import Decimal

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
D = Decimal


def test_export_returns_deployable_package() -> None:
    body = {
        "slope": "1.5",
        "intercept": "0.25",
        "error_limit": "0.6",
        "reading_min": 0,
        "reading_max": 4095,
    }
    response = client.post("/coefficients/export", json=body)
    assert response.status_code == 200, response.text
    data = response.json()

    package = data["package"]
    assert package["reading_min"] == 0
    assert package["reading_max"] == 4095
    assert -32768 <= package["a"] <= 32767
    assert -(1 << 31) <= package["b"] <= (1 << 31) - 1
    assert 0 <= package["shift"] <= 15

    # Echoed decimal inputs come back as the exact strings submitted.
    assert data["slope"] == "1.5"
    assert data["intercept"] == "0.25"
    assert data["error_limit"] == "0.6"
    assert D(data["max_abs_error"]) <= D("0.6")
    assert 0 <= data["max_error_reading"] <= 4095


def test_exported_package_is_compliant_at_every_reading() -> None:
    slope, intercept, limit = D("1.5"), D("0.25"), D("0.6")
    data = client.post(
        "/coefficients/export",
        json={
            "slope": "1.5",
            "intercept": "0.25",
            "error_limit": "0.6",
            "reading_min": 10,
            "reading_max": 900,
        },
    ).json()
    package = data["package"]

    for reading in range(10, 901):
        trial = client.post(
            "/coefficients/trial", json={"package": package, "reading": reading}
        )
        assert trial.status_code == 200, trial.text
        output = D(trial.json()["output"])
        model = slope * D(reading) + intercept
        assert abs(output - model) <= limit


def test_trial_matches_board_rule_including_negative_shift() -> None:
    package = {
        "reading_min": 0,
        "reading_max": 4095,
        "a": -3,
        "b": -7,
        "shift": 1,
    }
    response = client.post(
        "/coefficients/trial", json={"package": package, "reading": 10}
    )
    assert response.status_code == 200
    result = response.json()
    assert result["accumulated"] == -37
    # Arithmetic right shift floors: -37 >> 1 == -19.
    assert result["output"] == -19
    assert result["within_package_interval"] is True


def test_export_rejects_bad_decimal_strings() -> None:
    for bad in ("1e3", "NaN", "Infinity", "0x10", ""):
        response = client.post(
            "/coefficients/export",
            json={
                "slope": bad,
                "intercept": "0",
                "error_limit": "0.1",
                "reading_min": 0,
                "reading_max": 1,
            },
        )
        assert response.status_code == 422, bad


def test_export_rejects_negative_error_limit() -> None:
    response = client.post(
        "/coefficients/export",
        json={
            "slope": "1",
            "intercept": "0",
            "error_limit": "-0.1",
            "reading_min": 0,
            "reading_max": 1,
        },
    )
    assert response.status_code == 422


def test_export_rejects_reading_interval_outside_converter_range() -> None:
    response = client.post(
        "/coefficients/export",
        json={
            "slope": "1",
            "intercept": "0",
            "error_limit": "0.1",
            "reading_min": 0,
            "reading_max": 4096,
        },
    )
    assert response.status_code == 422


def test_export_rejects_swapped_interval_bounds() -> None:
    response = client.post(
        "/coefficients/export",
        json={
            "slope": "1",
            "intercept": "0",
            "error_limit": "0.1",
            "reading_min": 100,
            "reading_max": 10,
        },
    )
    assert response.status_code == 422


def test_export_with_no_encoding_returns_422_and_no_package() -> None:
    response = client.post(
        "/coefficients/export",
        json={
            "slope": "100000",
            "intercept": "0",
            "error_limit": "0.5",
            "reading_min": 0,
            "reading_max": 4095,
        },
    )
    assert response.status_code == 422
    body = response.json()
    assert "detail" in body
    assert "package" not in body


def test_trial_rejects_reading_outside_converter_range() -> None:
    package = {"reading_min": 0, "reading_max": 100, "a": 1, "b": 0, "shift": 0}
    response = client.post(
        "/coefficients/trial", json={"package": package, "reading": 5000}
    )
    assert response.status_code == 422


def test_trial_rejects_reading_outside_package_interval() -> None:
    package = {"reading_min": 0, "reading_max": 100, "a": 1, "b": 0, "shift": 0}
    response = client.post(
        "/coefficients/trial", json={"package": package, "reading": 200}
    )
    assert response.status_code == 422
    assert "outside the package interval" in response.json()["detail"]


def test_trial_reports_signed_32_overflow() -> None:
    package = {
        "reading_min": 0,
        "reading_max": 4095,
        "a": 32767,
        "b": 2147483647,
        "shift": 0,
    }
    response = client.post(
        "/coefficients/trial", json={"package": package, "reading": 4095}
    )
    assert response.status_code == 422
    assert "overflows signed 32 bits" in response.json()["detail"]


def test_trial_rejects_illegal_package_word_sizes() -> None:
    package = {"reading_min": 0, "reading_max": 10, "a": 40000, "b": 0, "shift": 0}
    response = client.post(
        "/coefficients/trial", json={"package": package, "reading": 5}
    )
    assert response.status_code == 422


def test_extra_fields_are_rejected_on_new_routes() -> None:
    response = client.post(
        "/coefficients/export",
        json={
            "slope": "1",
            "intercept": "0",
            "error_limit": "0.1",
            "reading_min": 0,
            "reading_max": 1,
            "unexpected": True,
        },
    )
    assert response.status_code == 422
