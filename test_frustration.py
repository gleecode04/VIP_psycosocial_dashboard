"""Tests for the rules-based frustration engine (frustration_math.py + frustration_rules.py).

Run directly (python test_frustration.py) or with pytest.
"""
import math

import pytest

from frustration_math import BaselineTracker, compute_signals, percent_change
from frustration_rules import HIGH, LOW, MEDIUM, as_prediction, evaluate


def test_percent_change_basic():
    assert percent_change(110, 100) == pytest.approx(10.0)
    assert percent_change(90, 100) == pytest.approx(-10.0)


@pytest.mark.parametrize("current,baseline", [
    (None, 100), (10, None), (10, 0), (10, -5), (float("nan"), 100), (True, 100),
])
def test_percent_change_invalid_returns_none(current, baseline):
    assert percent_change(current, baseline) is None


def test_baseline_tracker_freezes_after_minutes():
    tracker = BaselineTracker(minutes=3, keys=("eda", "hr"))
    for eda, hr in [(2.0, 70), (2.4, 72), (2.8, 74), (10.0, 120)]:
        tracker.add({"eda": eda, "hr": hr})
    assert tracker.ready
    values = tracker.values()
    assert values["eda"] == pytest.approx(2.4)
    assert values["hr"] == pytest.approx(72.0)


def test_baseline_tracker_skips_missing_values():
    tracker = BaselineTracker(minutes=2, keys=("eda",))
    tracker.add({"eda": None})
    tracker.add({"eda": 5.0})
    assert tracker.ready
    assert tracker.values()["eda"] == pytest.approx(5.0)


def test_compute_signals_matches_rule_keys():
    current = {"eda": 3.2, "scr": 5.5, "hr": 84, "rmssd": 31, "sdnn": 40}
    baseline = {"eda": 2.5, "scr": 4.2, "hr": 75, "rmssd": 38, "sdnn": 48}
    signals = compute_signals(current, baseline)
    assert set(signals) == {"eda_pct", "scr_pct", "hr_pct", "rmssd_pct", "sdnn_pct"}
    assert signals["eda_pct"] == pytest.approx(28.0)


def test_evaluate_defaults_to_low_with_no_signals():
    result = evaluate({})
    assert result.level == LOW
    assert result.cause is None


def test_evaluate_rework_high():
    signals = {"eda_pct": 35, "scr_pct": 45, "hr_pct": 20, "rmssd_pct": -30, "sdnn_pct": -30}
    context = {"repeated_failures": 6}
    result = evaluate(signals, context)
    assert result.level == HIGH
    assert result.cause == "rework"


def test_evaluate_schedule_pressure_medium():
    signals = {"eda_pct": 16, "hr_pct": 16, "rmssd_pct": -22, "sdnn_pct": -22}
    context = {"delay_pct": 15}
    result = evaluate(signals, context)
    assert result.level == MEDIUM
    assert result.cause == "schedule_pressure"


def test_evaluate_missing_condition_does_not_match():
    # High rework thresholds but no repeated_failures supplied -> that condition fails.
    signals = {"eda_pct": 35, "scr_pct": 45, "hr_pct": 20, "rmssd_pct": -30, "sdnn_pct": -30}
    result = evaluate(signals, context=None)
    assert result.level == LOW


def test_evaluate_nan_treated_as_missing():
    signals = {"eda_pct": 35, "scr_pct": 45, "hr_pct": 20, "rmssd_pct": float("nan"), "sdnn_pct": -30}
    context = {"repeated_failures": 6}
    result = evaluate(signals, context)
    assert result.level == LOW


def test_as_prediction_shapes_result_for_voice_coach():
    result = evaluate({"eda_pct": 35, "scr_pct": 45, "hr_pct": 20, "rmssd_pct": -30, "sdnn_pct": -30},
                       {"repeated_failures": 6})
    prediction = as_prediction(result)
    assert prediction == {
        "label": "high",
        "confidence": None,
        "ready": True,
        "cause": "rework",
        "cause_label": "Rework / Repeated Task Failure",
        "source": "rules",
    }


def test_as_prediction_handles_none():
    assert as_prediction(None) == {"label": None, "confidence": None, "ready": False}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
