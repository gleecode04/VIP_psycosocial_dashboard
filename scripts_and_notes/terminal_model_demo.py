"""Terminal demo for Video 1 (Individual Models): a live terminal session
that actually drives the real dashboard/mobile app, showing real model
execution with a deliberately mixed low/medium/high sequence for both
stress and posture (independent of each other), and a clearly delineated
banner every time a real voice-feedback alert fires.

This is not a disconnected print script -- it genuinely powers the display:
  - Stress/mental-demand: runs a tiny Flask /latest server on port 7001
    (the same shape mock_poller.py serves), but each tick's prediction is
    computed by the REAL frustration rules engine (frustration_rules.py)
    and the REAL trained mental-demand model, via biomarker_runtime's
    LiveBiomarkerPredictor -- exactly what avro_stream_poller_with_ml.py
    uses in production. serve_dashboard.py (already running on :8000)
    polls this /latest every 5s, so the admin dashboard and mobile app
    update from it like any other live source.
  - Posture: POSTs synthetic accelerometer readings straight to the
    already-running serve_dashboard.py's real posture endpoints, so the
    REAL posture_dbr.py calibration/classification and posture_feedback.py
    voice-trigger logic run inside that same server process.

Usage:
    1. Make sure serve_dashboard.py is already running on :8000.
    2. Stop mock_poller.py / avro_stream_poller_with_ml.py if running
       (only one process can bind port 7001).
    3. python scripts_and_notes/terminal_model_demo.py
    4. Open psychosocial_dashboard.html / /mobile in a browser to show the
       display updating in sync with this terminal, for the recording.
"""
import math
import sys
import textwrap
import threading
import time
from datetime import datetime
from pathlib import Path

import requests
from flask import Flask, jsonify

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from biomarker_runtime import LiveBiomarkerPredictor  # noqa: E402
from risk_score import RollingRiskScorer  # noqa: E402
from system_message_api import register_system_message_routes  # noqa: E402

DASHBOARD_BASE = "http://127.0.0.1:8000"
PARTICIPANT_ID = "TERMINAL-DEMO-01"
TICK_SECONDS = 6  # >= live_dashboard_backend's 5s poll interval, so every tick lands

RESET, BOLD, DIM = "\033[0m", "\033[1m", "\033[2m"
RED, YELLOW, GREEN, CYAN = "\033[91m", "\033[93m", "\033[92m", "\033[96m"
LEVEL_COLOR = {"low": GREEN, "medium": YELLOW, "high": RED, "pending": DIM}

# ---- Stress: synthetic Empatica-style signals, real baseline ~1.0/70/40/50 ----
STRESS_PRESETS = {
    "low":    {"eda": 1.02, "scr": 1.01, "hr": 71, "rmssd": 39, "sdnn": 49, "interruptions": 0},
    "medium": {"eda": 1.25, "scr": 1.30, "hr": 80, "rmssd": 40, "sdnn": 50, "interruptions": 2},
    "high":   {"eda": 1.40, "scr": 1.50, "hr": 84, "rmssd": 28, "sdnn": 35, "interruptions": 5},
}
# A genuine mixture, not a clean ramp -- stress and posture are independent
# risk channels in this system, so they deliberately desync here too. Each
# includes two separate 3-in-a-row "high" runs (the real escalation gate
# both frustration_coach.py and posture_feedback.py require) so a voice
# alert is guaranteed to fire twice per loop, at two different escalation
# tiers, rather than leaving it to chance.
STRESS_SEQUENCE = [
    "low", "medium", "high", "high", "high",       # 1st fire -> checkin tier
    "medium", "low", "medium",
    "high", "high", "high",                        # 2nd fire -> microbreak tier
    "low", "medium", "low", "medium", "low",
]
POSTURE_SEQUENCE = [
    "medium", "low", "medium", "high", "high", "high",  # 1st fire
    "low", "medium", "low",
    "high", "high", "high",                              # 2nd fire (re-armed after dropping below High)
    "medium", "low", "medium", "low",
]

POSTURE_ANGLE_DEG = {"low": 10.0, "medium": 30.0, "high": 55.0}
WINDOW_READINGS = 10       # posture_ml.windows.WINDOW_SIZE_READINGS
CALIBRATION_READINGS = 10  # posture_live_bridge.CALIBRATION_READINGS


def _deg_to_gravity_vector(deg):
    rad = math.radians(deg)
    return math.sin(rad), 0.0, math.cos(rad)


def _post_posture_reading(t, ax, ay, az):
    try:
        requests.post(f"{DASHBOARD_BASE}/api/posture/reading",
                      json={"t": t, "ax": ax, "ay": ay, "az": az}, timeout=15)
    except requests.RequestException:
        pass


def _get_json(path):
    try:
        r = requests.get(f"{DASHBOARD_BASE}{path}", timeout=15)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def setup_posture_session():
    """Connects + starts a real posture_live_bridge session, then runs the
    real two-phase calibration (neutral hold, then a slight forward-lean
    reference) so later windows get genuine tilt_deg/pitch/roll/cause
    output, not placeholder numbers."""
    requests.post(f"{DASHBOARD_BASE}/api/posture/connection", json={"connected": True}, timeout=15)
    requests.post(f"{DASHBOARD_BASE}/api/posture/session/start", json={"mode": "dbr"}, timeout=15)
    t = 0.0
    for _ in range(CALIBRATION_READINGS):
        _post_posture_reading(t, 0.0, 0.0, 1.0)  # neutral: straight up
        t += 0.1
    ax, ay, az = _deg_to_gravity_vector(10.0)
    for _ in range(CALIBRATION_READINGS):
        _post_posture_reading(t, ax, ay, az)  # slight forward-lean reference pose
        t += 0.1
    return t


def send_posture_window(t, label):
    ax, ay, az = _deg_to_gravity_vector(POSTURE_ANGLE_DEG[label])
    for _ in range(WINDOW_READINGS):
        _post_posture_reading(t, ax, ay, az)
        t += 0.1
    return t


# ---- Flask app, same /latest shape as mock_poller.py ----
app = Flask(__name__)
_lock = threading.Lock()
latest_sample = {
    "eda": None, "temp": None, "pulse_rate": None,
    "eda_time": None, "temp_time": None, "pulse_time": None,
    "participant_id": None,
    "source_prefix": "terminal-demo://individual-models",
    "updated_at": None,
    "observed_latency_seconds": 0.0,
    "note": "terminal_model_demo.py warming up",
    "predictions": None,
}


@app.route("/latest", methods=["GET"])
def latest_route():
    with _lock:
        return jsonify(latest_sample)


register_system_message_routes(app, latest_sample, lock=_lock)


def banner(title, text, color):
    width = 78
    print()
    print(color + BOLD + "#" * width + RESET)
    print(color + BOLD + f"##  >>> VOICE FEEDBACK TRIGGERED -- {title}" + RESET)
    for line in textwrap.wrap(text, width - 6):
        print(color + f"##  {line}" + RESET)
    print(color + BOLD + "#" * width + RESET)
    print()


def print_tick(tick, frustration, mental, risk, posture_status):
    print(f"{DIM}{'-' * 78}{RESET}")
    print(f"[{datetime.now():%H:%M:%S}]  TICK {tick}")

    if not frustration.get("ready"):
        print(f"  STRESS   : measuring baseline -- {frustration.get('reason', '')}")
    else:
        label = frustration["label"]
        lc = LEVEL_COLOR.get(label, "")
        cause = f"  (cause: {frustration.get('cause_label')})" if frustration.get("cause_label") else ""
        print(f"  STRESS   : {lc}{BOLD}{label.upper():<7}{RESET}{cause}"
              f"   [mental demand: {mental.get('label') or '--'}]")

    print(f"  COMBINED : overall={risk['overall']}  stress={risk['stress']}"
          f"  fatigue={risk['fatigue']}  cognitive={risk['cognitive']}")

    p_label = (posture_status.get("risk") or {}).get("label") or "pending"
    plc = LEVEL_COLOR.get(p_label, "")
    angle = posture_status.get("angle_deg")
    angle_str = f"{angle:.1f}deg" if isinstance(angle, (int, float)) else "--"
    cause_p = posture_status.get("cause")
    cause_p_str = f"  (cause: {cause_p})" if cause_p else ""
    print(f"  POSTURE  : {plc}{BOLD}{p_label.upper():<7}{RESET}  angle={angle_str}{cause_p_str}")


def run_demo():
    print("Individual Models -- terminal demo")
    print(f"Serving /latest on :7001 (real frustration rules + real mental-demand model).")
    print(f"Driving real posture classification on {DASHBOARD_BASE} (real posture_dbr.py).")
    print("Calibrating posture sensor + establishing a 3-tick stress baseline...\n")

    predictor = LiveBiomarkerPredictor(model_dir=ROOT / "models")
    risk_scorer = RollingRiskScorer()
    t_posture = setup_posture_session()

    # live_dashboard_backend.py's frustration-feedback state belongs to the
    # already-running serve_dashboard.py process and isn't reset just because
    # a new /latest source started -- without this, a stale message left over
    # from an earlier demo/test run would get printed as "new" on tick 0.
    # posture's own state *is* fully reset by setup_posture_session() above
    # (it calls session/start), so only the stress side needs this guard.
    stale_feedback = (_get_json("/api/frustration/latest") or {}).get("feedback") or {}
    last_frustration_said_at = stale_feedback.get("said_at")
    last_posture_said_at = None

    tick = 0
    while True:
        in_baseline = tick < 3
        stress_label = "low" if in_baseline else STRESS_SEQUENCE[(tick - 3) % len(STRESS_SEQUENCE)]
        preset = STRESS_PRESETS[stress_label]
        now_iso = datetime.now().isoformat(timespec="seconds")

        sample = {
            "participant_id": PARTICIPANT_ID,
            "eda": preset["eda"], "scr": preset["scr"], "hr": preset["hr"],
            "rmssd": preset["rmssd"], "sdnn": preset["sdnn"],
            "pulse_rate": preset["hr"], "temp": 33.8,
            "interruptions": preset["interruptions"],
            "repeated_failures": 0, "delay_pct": 0, "waiting_min": 0, "clarification_requests": 0,
            "updated_at": now_iso,
        }
        result = predictor.update(sample)
        frustration = result["frustration"]
        mental = result["mental_demand"]
        risk = risk_scorer.score(
            frustration_label=frustration.get("label"),
            mental_label=mental.get("label"),
            frustration_confidence=frustration.get("confidence"),
            mental_confidence=mental.get("confidence"),
        )

        with _lock:
            latest_sample.update({
                "eda": preset["eda"], "temp": 33.8, "pulse_rate": preset["hr"],
                "eda_time": now_iso, "temp_time": now_iso, "pulse_time": now_iso,
                "participant_id": PARTICIPANT_ID,
                "updated_at": now_iso,
                "observed_latency_seconds": 0.0,
                "note": f"terminal demo tick={tick} stress_target={stress_label}",
                "predictions": {**result, "risk": risk},
            })

        posture_label = POSTURE_SEQUENCE[tick % len(POSTURE_SEQUENCE)]
        t_posture = send_posture_window(t_posture, posture_label)
        posture_status = _get_json("/api/posture/latest") or {}

        print_tick(tick, frustration, mental, risk, posture_status)

        # Give live_dashboard_backend.py (polls /latest every 5s) time to
        # pick this tick up and run the real frustration_coach escalation
        # before we check whether a voice alert just fired.
        time.sleep(max(1.0, TICK_SECONDS - 0.5))

        fr_status = _get_json("/api/frustration/latest") or {}
        feedback = fr_status.get("feedback")
        if feedback and feedback.get("said_at") and feedback["said_at"] != last_frustration_said_at:
            last_frustration_said_at = feedback["said_at"]
            banner("STRESS", feedback["text"], RED)

        posture_status2 = _get_json("/api/posture/latest") or {}
        msg = posture_status2.get("system_message")
        if msg and msg.get("said_at") and msg["said_at"] != last_posture_said_at \
                and msg.get("kind") == "high_risk_feedback":
            last_posture_said_at = msg["said_at"]
            banner("POSTURE", msg["text"], RED)

        tick += 1


if __name__ == "__main__":
    server_thread = threading.Thread(
        target=lambda: app.run(host="127.0.0.1", port=7001, debug=False, use_reloader=False),
        daemon=True,
    )
    server_thread.start()
    time.sleep(1.0)
    try:
        run_demo()
    except KeyboardInterrupt:
        print("\nStopped.")
