"""Tests for the cause-aware frustration voice-feedback trigger (frustration_coach.py).

Run directly (python test_frustration_coach.py) or with pytest.
"""
import pytest

from frustration_coach import (
    INITIAL_STATE,
    TIER_CHECKIN,
    TIER_MICROBREAK,
    TIER_REQUIRED_BREAK,
    advance_frustration_coach,
)

PID = "P1"


def info(label, cause=None, cause_label=None, ready=True):
    return {"label": label, "ready": ready, "cause": cause, "cause_label": cause_label}


def test_not_ready_is_ignored():
    state, events = advance_frustration_coach(INITIAL_STATE, PID, info(None, ready=False))
    assert events == []
    assert state.consecutive_high == 0
    assert state.total_high_run == 0
    assert state.times_fired == 0


def test_low_never_fires_and_resets():
    state, events = advance_frustration_coach(INITIAL_STATE, PID, info("low"))
    assert events == []
    assert state.consecutive_high == 0


def test_medium_never_fires():
    state, events = advance_frustration_coach(INITIAL_STATE, PID, info("medium"))
    assert events == []


def test_three_consecutive_high_fires_checkin():
    state = INITIAL_STATE
    events = []
    for _ in range(3):
        state, events = advance_frustration_coach(state, PID, info("high"))
    assert len(events) == 1
    assert events[0].tier == TIER_CHECKIN
    assert state.consecutive_high == 0
    assert state.times_fired == 1


def test_two_highs_alone_do_not_fire():
    state = INITIAL_STATE
    for _ in range(2):
        state, events = advance_frustration_coach(state, PID, info("high"))
    assert events == []
    assert state.consecutive_high == 2


def test_medium_in_the_middle_resets_the_streak():
    state = INITIAL_STATE
    state, _ = advance_frustration_coach(state, PID, info("high"))
    state, _ = advance_frustration_coach(state, PID, info("high"))
    state, events = advance_frustration_coach(state, PID, info("medium"))
    assert events == []
    assert state.consecutive_high == 0
    state, events = advance_frustration_coach(state, PID, info("high"))
    assert events == []  # streak restarted, only 1 high so far


def test_second_unbroken_run_of_three_fires_microbreak():
    state = INITIAL_STATE
    for _ in range(3):
        state, events = advance_frustration_coach(state, PID, info("high"))
    assert events[0].tier == TIER_CHECKIN
    for _ in range(3):
        state, events = advance_frustration_coach(state, PID, info("high"))
    assert events[0].tier == TIER_MICROBREAK
    assert events[0].minutes == 6


def test_third_unbroken_run_fires_required_break_and_stays_there():
    state = INITIAL_STATE
    for _ in range(9):
        state, events = advance_frustration_coach(state, PID, info("high"))
    assert events[0].tier == TIER_REQUIRED_BREAK
    for _ in range(3):
        state, events = advance_frustration_coach(state, PID, info("high"))
    assert events[0].tier == TIER_REQUIRED_BREAK


def test_participant_change_resets_state():
    state = INITIAL_STATE
    for _ in range(3):
        state, _ = advance_frustration_coach(state, PID, info("high"))
    state, events = advance_frustration_coach(state, "P2", info("high"))
    assert events == []
    assert state.participant_id == "P2"
    assert state.consecutive_high == 1


def test_cause_specific_wording_used_when_cause_known():
    state = INITIAL_STATE
    for _ in range(3):
        state, events = advance_frustration_coach(state, PID, info("high", cause="equipment", cause_label="Equipment / Tool Problems"))
    assert "equipment" in events[0].text.lower()


def test_falls_back_to_generic_wording_when_cause_unknown():
    state = INITIAL_STATE
    for _ in range(3):
        state, events = advance_frustration_coach(state, PID, info("high", cause=None))
    assert events[0].text == "You seem frustrated. Pause for a moment, take three slow breaths, and grab some water."


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
