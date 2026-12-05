"""Replace the noisy, auto-accumulated check-in history (hundreds of
unanswered "No answer" rows from running mock_poller unattended) with a
small, clean, realistic set for the Research tab demo.

Run from the repo root:
    python scripts_and_notes/seed_demo_checkins.py

Safe to re-run: it clears live_output/<participant>/checkins.{csv,json}
for the demo participant first, then writes exactly the rows below.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import checkin
import checkin_bridge

PARTICIPANT_ID = "DEMO-P01"


def _clear_existing(participant_id: str) -> None:
    participant_dir = checkin_bridge.LIVE_OUTPUT_DIR / participant_id
    for name in ("checkins.csv", "checkins.json"):
        path = participant_dir / name
        if path.exists():
            path.unlink()


def _seed() -> None:
    bridge = checkin_bridge.CheckinBridge()
    now = datetime.now()

    rows = [
        # 1) Stress check-in, confirmed high -- worker agreed they were stressed.
        dict(
            trigger_source=checkin.STRESS,
            stress_label="high", mental_label="medium", posture_label=None,
            moment_time=now - timedelta(hours=2, minutes=10),
            stressed_raw="Yes", mental_raw="A little",
        ),
        # 2) Mental-demand check-in, false alarm -- worker said no, model said high.
        dict(
            trigger_source=checkin.MENTAL_LOAD,
            stress_label="medium", mental_label="high", posture_label=None,
            moment_time=now - timedelta(hours=1, minutes=35),
            stressed_raw="A little", mental_raw="No",
        ),
        # 3) Posture check-in, confirmed high.
        dict(
            trigger_source=checkin.POSTURE,
            stress_label=None, mental_label=None, posture_label="high",
            moment_time=now - timedelta(minutes=50),
            posture_raw="Yes",
        ),
        # 4) Self-report -- worker proactively tapped "Tell CHAP", no model agreement computed.
        dict(
            is_self_report=True,
            stress_label="medium", mental_label="medium", posture_label=None,
            moment_time=now - timedelta(minutes=12),
            free_text="Running behind on this task, could use a short break soon.",
        ),
    ]

    for i, row in enumerate(rows):
        moment_time = row["moment_time"]
        asked_at = moment_time + timedelta(seconds=5)
        answered_at = asked_at + timedelta(seconds=20)
        question = checkin.PendingQuestion(
            question_id=f"seed-{i}",
            participant_id=PARTICIPANT_ID,
            trigger_source=row.get("trigger_source", "self_report"),
            stress_label_at_ask=row.get("stress_label"),
            mental_label_at_ask=row.get("mental_label"),
            posture_label_at_ask=row.get("posture_label"),
            moment_time=moment_time,
            asked_at=asked_at,
        )
        bridge._persist_resolved(
            question,
            answered_at=answered_at,
            stressed_raw=row.get("stressed_raw"),
            mental_raw=row.get("mental_raw"),
            posture_raw=row.get("posture_raw"),
            free_text=row.get("free_text"),
            is_self_report=row.get("is_self_report", False),
        )

    print(f"Seeded {len(rows)} clean check-in rows for {PARTICIPANT_ID}.")


if __name__ == "__main__":
    _clear_existing(PARTICIPANT_ID)
    _clear_existing("LIVE-POLAR-01")
    _seed()
