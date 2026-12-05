# Integrated Psychosocial Dashboard + Live Wristband ML

This package combines the historical psychosocial dashboard with the live wristband stream, a rules-based frustration/posture engine, voice (TTS) feedback, and a worker-facing mobile app — all served by the same Flask backend.

## Quick start (demo mode, no AWS needed)

```bash
pip install -r requirements.txt

# Terminal 1 — synthetic data feed (cycles through low/medium/high scenarios)
python mock_poller.py

# Terminal 2 — dashboard + mobile app server
python serve_dashboard.py
```

Then open:
- **Supervisor dashboard:** http://127.0.0.1:8000/psychosocial_dashboard.html
- **Worker mobile app:** http://127.0.0.1:8000/mobile

`serve_dashboard.py` binds to `0.0.0.0`, so the mobile app is also reachable from a phone on the same Wi-Fi at `http://<your-laptop's-LAN-IP>:8000/mobile` (find your LAN IP with `ipconfig getifaddr en0` on macOS). On the phone, use **Add to Home Screen** for a full-screen, app-like experience (`mobile_manifest.json` provides the PWA config).

For a real Polar H10 session instead of mock data, run `avro_stream_poller_with_ml.py` in place of `mock_poller.py` (see "Live wristband mode" below).

## Polar H10 EXG · 200 ms RMS

The sensor panel (synced from the `VIP_polarH` project) displays the **EXG 200 ms RMS**
signal. It reuses `polar-h10` for Bluetooth and the filter/RMS implementation extracted
from [polar-h10-visualizer](https://github.com/yhzhao343/polar-h10-visualizer):
`src/consts.ts` and `src/PolarH10VisualizerRow.ts`, commit
`771559bc6ba6e2f13b43f02e1e7b026b1ec7473e` (Yuhui Zhao, ISC). Defaults are a Fili
Butterworth highpass (`order: 4`, cutoff 25 Hz), 130 Hz EXG sampling, and a 200 ms /
26-sample RMS window over the filtered signal.

Open the dashboard in Chrome or Edge and click **Connect Polar H10**. Use localhost or
HTTPS and allow Bluetooth access. For firmware 4+, pair the H10 in your OS first. The
panel shows one RMS value and one RMS chart. Disconnect clears the session; missing
samples become unavailable after five seconds, and unexpected disconnections trigger
bounded reconnection attempts.

The integration source is `sensor/driver.js` (device library wrapper),
`sensor/controller.js` (EXG connection state machine), `sensor/data.js` (upstream
filter/RMS), and `sensor/panel.js` (RMS display). `assets/polar-panel.js` is the
pre-bundled build (esbuild output with `fili` and `polar-h10` inlined) that
`psychosocial_dashboard.html` loads directly — no `npm install`/build step is required
to run it as-is. Rebuild it only if you change the `sensor/*.js` source.
No Polar heart-rate, RR/HRV, acceleration, or raw waveform views are included.
Existing wristband data, psychological models, and historical dashboard views remain
independent and unchanged.

## What changed
- The dashboard now pulls live biomarker predictions from `avro_stream_poller_with_ml.py` (or `mock_poller.py` in demo mode).
- A **Live worker** is injected into the worker queue for both dashboard lanes:
  - **Frustration** — now a rules-based Decision-Based Rule (DBR) engine (`frustration_math.py` + `frustration_rules.py`), not a trained classifier. It compares EDA/SCR/HR/RMSSD/SDNN against each worker's own 3-minute rolling baseline and classifies Low/Medium/High with an attributed cause (rework, schedule pressure, equipment, material shortage, poor communication).
  - **Mental Demand** — still the trained `mental_demand_model.joblib` classifier.
- A deterministic **combined risk score** (`risk_score.py`) blends Frustration (50%), Fatigue (18%, derived from whichever of the other two is worse), and Mental Demand (32%) into one 0–100 number, banded at 60 ("Caution") / 78 ("High"), so the dashboard chart and the spoken alert always agree.
- The dashboard auto-refreshes every 5 seconds. Zone, summary, alerts, and worker queue all update to include the live worker.
- **Voice feedback**: when a worker's Frustration or Posture reading is High for 3 consecutive readings, a spoken alert fires via Kokoro-82M (local, offline neural TTS — `tts_utils.py`), escalating across 3 tiers (check-in → suggested microbreak → required break) the longer the condition continues. Logic lives in `frustration_coach.py` (frustration) and `posture_dbr.py`/`posture_feedback.py` (posture).
- **Mobile worker app** (`mobile_dashboard.html`, served at `/mobile`): an Apple-Health-style single page for the worker themselves — just "Stress: High/Low" and "Posture: Good/Caution/High Risk," no charts or config. A **Start Work** button arms voice alerts (spoken on the phone itself via the Web Speech API) and starts the posture session; it reuses the exact same Polar H10 Bluetooth pairing code as the admin dashboard (`sensor/posture_entry.js`), so there is no duplicated prediction logic anywhere in the stack.

## Live wristband mode
To use a real Polar H10 / Empatica stream instead of mock data, start the poller first:
```bash
python avro_stream_poller_with_ml.py
```
That serves the live endpoint at `http://127.0.0.1:7001/latest`. Then start `serve_dashboard.py` as in Quick Start above. AWS/S3 credentials for the wristband data source go in a `.env` file (see `python-dotenv` usage in `avro_stream_poller_with_ml.py`); without them, prefer `mock_poller.py` for a fully offline demo.

## Mobile app notes
- **iOS Safari cannot pair Bluetooth devices** (a WebKit-wide limitation, not a bug) — pair the Polar H10 from a Bluetooth-capable browser (desktop Chrome/Edge, or Android Chrome) first. Once paired there, readings are available to any phone on the same network via `/mobile`; `mobile_dashboard.html` shows an explanatory note instead of a broken "Connect" button on unsupported browsers.
- On iPhone, open `/mobile` in Safari, tap the Share icon, then **Add to Home Screen** for a full-screen app icon (`mobile_manifest.json`).
- `GET /api/frustration/latest` and `GET /api/posture/latest` are the two endpoints the mobile app polls every 2 seconds; both are plain JSON and easy to curl for debugging.

## Notes
- The dashboard still includes the original historical sessions.
- The live worker appears with `mode = Live` and updates as new minute-level data arrives.
- Mental Demand may show **Pending** until the second minute sample arrives, because that model needs two minute-level points.

## Closed-loop check-ins (see `Closed loop Guide.md`)

The dashboard's **Frustration & Mental Demand** tab now asks the worker a quick
Yes/A little/No "Quick check" whenever a High prediction fires (at most once
every 15 minutes, about a moment from the last 30 minutes, auto-expiring after
10 minutes unanswered), and offers a **How do you feel? Tell CHAP** button to
report in any time. Answers are saved per worker under `live_output/<id>/`
(`checkins.csv` for Excel, `checkins.json` with the sensor features of that
moment) and summarized on the new **Research** tab (predictions by level,
and how often each source's High call was confirmed).

Once you have at least 20 answered check-ins (with both a confirmed "high"
and a "false alarm"), retrain a candidate model and check whether it's safe
to deploy:
```bash
python retrain_from_checkins.py                  # report only, no changes made
python retrain_from_checkins.py --apply            # deploy if the candidate passes the safety gate
```
It only switches the live `models/*.joblib` file if the candidate is at least
as good on the workers' own answers (leave-one-worker-out) and loses no more
than 0.02 balanced accuracy on the original study participants
(leave-one-participant-out, using the labeled CSVs still under
`~/Desktop/Final Files to Use for the Script/`, or pass `--study-data`). The
replaced model is backed up next to itself (`*.bak.joblib`), never deleted.
Restart `avro_stream_poller_with_ml.py` / `mock_poller.py` afterwards to load
the new model — there's no hot-reload. Run `python test_checkin.py` for the
ask/expire timing-rule unit tests.

One divergence from the guide worth knowing: it describes mental load on a
Low/Medium/**High/Very High** scale from "workbook DBR rules." Neither a
fourth level nor that rule set exists in this codebase — the trained
`mental_demand_model` only ever emits low/medium/high — so the check-in gate
and `ASK_LOAD` setting use the closest existing equivalent ("high") instead.

## Testing
```bash
pytest
```
Covers the frustration DBR math/rules (`test_frustration.py`), the voice-coach escalation state machine (`test_frustration_coach.py`), and the check-in timing rules (`test_checkin.py`).

## Files
- `serve_dashboard.py` — runs the integrated dashboard + mobile app server (`/`, `/mobile`, and the posture/frustration APIs)
- `live_dashboard_backend.py` — polls the live stream, runs the combined risk score, and injects the live worker + frustration status into dashboard data
- `psychosocial_dashboard.html` — supervisor-facing dashboard front end
- `mobile_dashboard.html`, `mobile_manifest.json` — worker-facing Apple-Health-style mobile app (PWA)
- `dashboard_data.json` — historical baseline dataset
- `avro_stream_poller_with_ml.py` — live wristband polling + ML/DBR prediction API
- `mock_poller.py` — demo-safe synthetic `/latest` source (no AWS needed), cycling through low/medium/high scenarios with attributed causes
- `biomarker_runtime.py` — runtime predictor helper (Mental Demand ML model + frustration DBR baseline tracking)
- `frustration_math.py`, `frustration_rules.py` — frustration DBR engine: per-worker baseline tracking and Low/Medium/High classification with cause attribution
- `frustration_coach.py` — 3-tier (check-in → microbreak → required break) voice-feedback escalation state machine for frustration
- `task_context.py` — per-participant task context (delays, interruptions, rework) used by the frustration cause attribution
- `risk_score.py` — deterministic combined risk score (Frustration/Fatigue/Mental Demand → one 0–100 number)
- `posture_dbr.py`, `posture_feedback.py`, `posture_ml/`, `posture_live_bridge.py` — posture risk DBR + ML forecasting model + voice feedback + Bluetooth session bridge
- `train_posture_risk_model.py` — trains/retrains the posture risk forecasting model from labeled CSVs (LOPO cross-validation)
- `models/` — trained model files and metadata
- `tts_utils.py` — Kokoro-82M (local, offline neural TTS) voice synthesis used by both the frustration and posture feedback systems
- `speak_biomarker_labels.py`, `construction_stress_speech.py`, `stress_state.py` — original construction-worker stress speech demo scripts; see `TTS_SETUP.md`
- `checkin.py` — pure ask/expire timing rules and settings for the closed loop (see `test_checkin.py`)
- `checkin_bridge.py` — storage (`live_output/<id>/checkins.{csv,json}`) and agreement stats around `checkin.py`
- `retrain_from_checkins.py` — builds and safely deploys a candidate Mental Demand model from check-in answers (`Closed loop Guide.md` steps 9–10)
- `REALTIME_RESEARCH.md` — research notes on real-time (vs. polling) options for EmbracePlus data
- `sensor/`, `assets/polar-panel.js` — Polar H10 EXG sensor panel + Bluetooth pairing, shared by both the admin dashboard and the mobile app
- `final_semester_report.md` — end-of-semester project report (architecture, model performance, demo plan)
