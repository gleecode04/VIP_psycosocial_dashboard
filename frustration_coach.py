"""Pure state machine for cause-aware frustration voice feedback.

Mirrors posture_feedback.py's "3 consecutive High" pattern (the course-wide
spec: Medium is never spoken, High-risk feedback only after three
consecutive High predictions, a Low/Medium reading resets the streak) but
adds the two things frustration needs that posture doesn't:

  1. Three escalating tiers instead of one -- the first 3-in-a-row fires a
     gentle "checkin", a second unbroken run of 3 fires "microbreak", and
     every run after that fires "required_break" (ConsecutiveHighRule's
     `times_fired` behavior, from the reference implementation this was
     ported from -- see notify_policy.py).
  2. Cause-aware wording -- frustration_rules.py already attributes *why*
     a reading is High (rework, schedule_pressure, equipment,
     material_shortage, poor_communication); the message picks a
     cause-specific line when one exists and falls back to the generic
     tier wording otherwise.

No I/O here on purpose, matching stress_state.py / posture_feedback.py:
this keeps the trigger + wording rule independently unit-testable without
a running poller, a TTS engine, or a browser.
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

HIGH_STREAK_THRESHOLD = 3

TIER_CHECKIN = "checkin"
TIER_MICROBREAK = "microbreak"
TIER_REQUIRED_BREAK = "required_break"

# 1st unbroken 3-in-a-row -> checkin, 2nd -> microbreak, 3rd+ -> required_break.
_TIER_BY_FIRE_COUNT = {1: TIER_CHECKIN, 2: TIER_MICROBREAK}

# Generic wording per tier (first/default phrasing only -- no randomized
# "--vary" variants, so the spoken text is deterministic and testable).
# Ported from speak_biomarker_labels.py's COACH_MESSAGES["en"].
GENERIC_MESSAGES = {
    TIER_CHECKIN: "You seem frustrated. Pause for a moment, take three slow breaths, and grab some water.",
    TIER_MICROBREAK: "Frustration has stayed high for {minutes} minutes. Finish your current step safely, then step back for two minutes.",
    TIER_REQUIRED_BREAK: "Frustration has been high for {minutes} minutes. Stop at a safe point and take a ten minute break.",
}

# Cause-specific wording, keyed by frustration_rules.py's cause id. Ported
# from speak_biomarker_labels.py's CAUSE_MESSAGES["en"]. A cause missing
# from this table (or no cause at all) falls back to GENERIC_MESSAGES.
CAUSE_MESSAGES = {
    "rework": {
        TIER_CHECKIN: "Redoing work is frustrating. How are you doing? Take a breath before the next attempt.",
        TIER_MICROBREAK: "{minutes} minutes of repeated rework. Take a two minute break, then look at the task with fresh eyes.",
        TIER_REQUIRED_BREAK: "{minutes} minutes of rework and rising frustration. Please take a required break and ask your supervisor to review the task.",
    },
    "schedule_pressure": {
        TIER_CHECKIN: "The schedule is tight today. How are you holding up? Stay steady, one task at a time.",
        TIER_MICROBREAK: "{minutes} minutes under schedule pressure. Take a short break; a clear head is faster.",
        TIER_REQUIRED_BREAK: "{minutes} minutes of schedule pressure. Please take a required break and let your supervisor know about the delay.",
    },
    "equipment": {
        TIER_CHECKIN: "Equipment trouble can be frustrating. How are you doing? Check whether it can be swapped or fixed.",
        TIER_MICROBREAK: "{minutes} minutes fighting with the equipment. Take a short break and ask for a replacement tool.",
        TIER_REQUIRED_BREAK: "{minutes} minutes of equipment problems. Please take a required break and report the faulty tool.",
    },
    "material_shortage": {
        TIER_CHECKIN: "Waiting on materials is frustrating. How are you doing? Let your supervisor know what you need.",
        TIER_MICROBREAK: "{minutes} minutes waiting on materials. Use the time for a short break and ask for an update.",
        TIER_REQUIRED_BREAK: "{minutes} minutes of waiting and frustration. Please take a required break and escalate the material shortage.",
    },
    "poor_communication": {
        TIER_CHECKIN: "Unclear instructions are frustrating. How are you doing? Ask for clarification before continuing.",
        TIER_MICROBREAK: "{minutes} minutes of confusion. Take a short break, then ask your supervisor to confirm the instructions.",
        TIER_REQUIRED_BREAK: "{minutes} minutes of unclear communication. Please take a required break and get the instructions clarified.",
    },
}


@dataclass(frozen=True)
class FrustrationCoachState:
    participant_id: Optional[str] = None
    consecutive_high: int = 0     # High readings since the last tier fired (or since the run started)
    total_high_run: int = 0       # High readings since the run started (never reset by a tier firing)
    times_fired: int = 0          # tiers fired during this unbroken run of Highs


@dataclass(frozen=True)
class FrustrationCoachEvent:
    tier: str                      # "checkin" / "microbreak" / "required_break"
    minutes: int                   # approx. minutes high so far this run (1 sample ~= 1 minute)
    cause: Optional[str]
    cause_label: Optional[str]
    text: str


INITIAL_STATE = FrustrationCoachState()


def build_message(tier: str, cause: Optional[str], minutes: int) -> str:
    template = (CAUSE_MESSAGES.get(cause) or {}).get(tier) or GENERIC_MESSAGES[tier]
    return template.format(minutes=minutes)


def advance_frustration_coach(
    state: FrustrationCoachState,
    participant_id: str,
    frustration_info: dict,
) -> Tuple[FrustrationCoachState, List[FrustrationCoachEvent]]:
    """One pure transition per new frustration prediction.

    frustration_info is the dict biomarker_runtime.py's predictor returns
    for "frustration" (label / ready / cause / cause_label). A reading
    that isn't ready yet (baseline still measuring, missing inputs) is
    ignored -- it neither counts toward nor resets the streak.
    """
    if participant_id != state.participant_id:
        state = FrustrationCoachState(participant_id=participant_id)

    if not frustration_info or not frustration_info.get("ready") or frustration_info.get("label") is None:
        return state, []

    label = str(frustration_info["label"]).lower()
    if label != "high":
        if state.consecutive_high or state.total_high_run or state.times_fired:
            return FrustrationCoachState(participant_id=participant_id), []
        return state, []

    consecutive = state.consecutive_high + 1
    total = state.total_high_run + 1

    if consecutive >= HIGH_STREAK_THRESHOLD:
        times_fired = state.times_fired + 1
        tier = _TIER_BY_FIRE_COUNT.get(times_fired, TIER_REQUIRED_BREAK)
        cause = frustration_info.get("cause")
        cause_label = frustration_info.get("cause_label")
        new_state = FrustrationCoachState(
            participant_id=participant_id, consecutive_high=0, total_high_run=total, times_fired=times_fired,
        )
        event = FrustrationCoachEvent(
            tier=tier, minutes=total, cause=cause, cause_label=cause_label,
            text=build_message(tier, cause, total),
        )
        return new_state, [event]

    new_state = FrustrationCoachState(
        participant_id=participant_id, consecutive_high=consecutive, total_high_run=total, times_fired=state.times_fired,
    )
    return new_state, []
