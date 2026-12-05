# Demo Video Plan — 3 Required Videos

Covers the checklist items: **Individual Models**, **Combined Model**, and
**Mobile/Web Application**. Since there's no live Polar H10/Empatica feed
available while recording, Videos 1 and 2 use `mock_poller.py`'s scripted
low → medium → high → low scenario instead of a real sensor. This is not
hidden: `mock_poller.py`'s own API response already self-labels as
`"mock_poller.py: synthetic scenario data for demo purposes only. Not
derived from real EmbracePlus data or the trained models."` — say this out
loud once near the top of each video so the simulation is disclosed per the
assignment's requirement, then proceed normally. Every **number** quoted
below is real, pulled straight from `models/model_metadata.json` and
`models/posture_risk_forecast_model_metadata.json` in this repo — nothing
here is invented for the video.

Before recording either video, start the two servers:
```bash
cd /Users/glee/Desktop/VIP_psychological_dashboard
python mock_poller.py          # terminal 1 — synthetic biomarker feed, port 7001
python serve_dashboard.py      # terminal 2 — dashboard + mobile app, port 8000
```
Default timing: one full low → medium → high → low loop takes **~50 seconds**
(22 simulated minutes per 2s tick). That's enough to catch all three stages
without editing. If you want each stage to hold longer on screen, slow it
down before starting: `SIM_MINUTES_PER_TICK=10 python mock_poller.py`.

---

## Video 1 — Individual Models (execution, predictions, performance metrics)

**Target length:** ~2.5–3 min. Three models, ~50 seconds each.

### A) Mental Demand (trained ML classifier) — ~50s
1. Say on camera: "Mental Demand is a trained classifier running on live
   biomarker features." Open a terminal and run:
   ```bash
   curl -s http://127.0.0.1:7001/latest | python3 -m json.tool
   ```
   Point at `predictions.mental_demand.label` and `.confidence` in the output.
2. Run it again after a few seconds (`mock_poller.py` cycles the stage) to show
   the label changing as the scenario escalates.
3. Cut to `models/model_metadata.json` open in an editor. Scroll to the
   `"mental_demand"` block and read the real numbers on screen:
   **52.2% accuracy, macro-F1 0.52**, evaluated on **182 samples across 14
   sessions**, with grouped (by-session) cross-validation so no session leaks
   between train/test. Say plainly that this is close to chance for a 3-class
   problem — reported honestly, not hidden.

### B) Frustration (rules-based DBR engine) — ~50s
1. Say: "Frustration used to be a trained model; this semester it was replaced
   with a deterministic rules engine that compares each worker's own signals
   against their personal baseline." Re-run the same curl command, point at
   `predictions.frustration.label`, `.confidence`, and `.cause` /
   `.cause_label` (e.g. `"rework"` / `"Rework / Repeated Task Failure"`) —
   call out that this model explains *why*, which the old ML model couldn't.
2. Because it's a deterministic rules engine, there's no accuracy/confusion
   matrix to show — instead, show its correctness proof live:
   ```bash
   pytest test_frustration.py test_frustration_coach.py -v
   ```
   Let all **28 tests** scroll and pass on screen. Say: "every classification
   rule and every voice-feedback escalation tier is covered by a passing
   test, which is the right validation method for a rules engine."

### C) Posture (DBR + ML forecasting model) — ~50–60s
1. Say: "Posture has two layers: an immediate rules-based geometry check, and
   a machine-learning model that forecasts risk ahead of time." If a Polar
   H10 is available, pair it live (Chrome/Edge, `psychosocial_dashboard.html`
   → Posture tab → Connect) and show a live `angle_deg` / risk label updating
   as you lean. If no hardware is available for the recording, skip the live
   pairing and say so, then go straight to the metrics.
2. Open `results/confusion_and_participants.png` (or
   `results/model_comparison.png`) full-screen for a few seconds.
3. Read the real numbers from `models/posture_risk_forecast_model_metadata.json`:
   **67.9% balanced accuracy, 72.0% raw accuracy** across **282 test windows**
   from **6 participants**, using **Leave-One-Participant-Out (LOPO)**
   cross-validation — precision 0.66 / recall 0.68 / F1 0.67 across the three
   risk classes. Mention LOPO briefly: it tests on a worker the model has
   never seen, which is the harder and more honest bar.

---

## Video 2 — Combined Model (integration + final prediction outputs)

**Target length:** ~90s–2 min.

1. Open `risk_score.py` on screen, scroll to `RollingRiskScorer.score()`.
   Read the formula out loud: `overall = 0.50*stress + 0.18*fatigue +
   0.32*cognitive`, banded at 60 ("Caution") and 78 ("High"). Say that
   Frustration and Mental Demand each feed this independently, and Fatigue
   has no dedicated model — it's the worse of the other two.
2. With both servers still running, open `psychosocial_dashboard.html` in a
   browser and find the **Live** worker row. Let the mock scenario cycle;
   as the stage moves low → medium → high, point at:
   - the Frustration and Mental Demand labels changing independently, and
   - the single combined risk number/band changing in lockstep with them.
3. Optional, to make the "one number drives everything" point concrete:
   ```bash
   curl -s "http://127.0.0.1:8000/api/dashboard-data" | python3 -c \
     "import json,sys; d=json.load(sys.stdin); print(d['liveLatestSample']['predictions']['risk'])"
   ```
   Run it during a High moment and read `overall`/`stress`/`fatigue`/`cognitive`
   out loud against what's on screen.
4. Close the loop: open `/mobile` on a phone (or a second browser window) at
   the same time, during the same High moment, and let the voice alert fire.
   Say: "the dashboard's chart and the spoken alert are reading the exact
   same number, by construction — that's the point of combining the models
   into one score instead of letting each surface compute it separately."

---

## Video 3 — Mobile/Web Application (navigation + major functionality)

You said you'll record this one yourself — here's a shot list so nothing
gets missed:

1. Open `/mobile` on your phone over Wi-Fi. Show the two live cards —
   **Stress** and **Posture** — and the new biometric readouts under each:
   heart rate in bpm (with the little heartbeat-pulse animation on each new
   reading) and posture lean angle in degrees.
2. Tap **Start Work**. Show the Wristband/Posture-sensor chips turning on,
   and let a High moment fire a spoken alert out loud on the phone.
3. Tap the **Past Sessions** tab. Show the list (date, duration, and the
   Stress/Posture badges for that session's worst reading).
4. Tap into a session. Show the four stat tiles (avg/peak heart rate,
   avg/peak posture lean) and the two line charts.
5. Switch to the supervisor side: open `psychosocial_dashboard.html` and show
   its tabs — Frustration & Mental Demand, Posture, Research — to contrast
   the worker-facing simplicity with the supervisor-facing detail.

Note in the video (verbally or as a caption) that Steps 1–2 use the same
`mock_poller.py` synthetic scenario as Videos 1 and 2, if that's still what's
running — same disclosure rule applies.
