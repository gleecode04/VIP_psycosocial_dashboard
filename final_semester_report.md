# Final Semester Report — VIP Psychosocial & Posture Risk Dashboard

**Author of this section: Gyuwon Lee**
**Scope note:** This document covers the components Gyuwon Lee personally built and
integrated (the stress/frustration models, the posture models, the voice feedback
system, and the mobile worker-facing application). Sections that depend on
teammates' individual models, the team's full architecture diagram, hardware
photos, and the mandatory demonstration videos are marked **[TEAM TO COMPLETE]**
below rather than filled in with invented content — per the assignment's
requirement that every reported metric be backed by an actual evaluation result,
nothing in this document is estimated or fabricated.

---

## 1. Project Overview & System Architecture

### Problem statement
Construction and field workers are exposed to sustained physical and cognitive
strain (heat, repetitive tasks, schedule pressure, awkward postures) without any
continuous, objective way to flag when that strain crosses into a risk zone. This
project builds a closed-loop system that senses a worker's physiological state and
posture in real time, classifies risk with machine-learned and rule-based models,
and feeds that classification back to the worker (spoken alerts) and to a
supervisor-facing dashboard.

### My objective and solution
My part of the system covers two risk channels end-to-end — **psychosocial
stress (frustration / mental demand)** from an Empatica EmbracePlus wristband, and
**posture risk** from a chest-mounted Polar H10's accelerometer — plus the shared
pieces that turn either channel's prediction into something a worker actually
experiences: a natural-sounding spoken alert, a worker-facing mobile view, and a
supervisor-facing dashboard.

### System architecture and workflow
```
 Empatica EmbracePlus (EDA, temp, pulse, SCR, HR, RMSSD, SDNN)
          │  uploads per-minute CSVs to S3
          ▼
 avro_stream_poller_with_ml.py  (Flask, :7001)
          │  biomarker_runtime.py → frustration_rules.py (DBR) + mental_demand ML model
          ▼
 live_dashboard_backend.py  (polls :7001, inside serve_dashboard.py)
          │  frustration_coach.py (cause-aware 3-tier voice-feedback trigger)
          ▼
 serve_dashboard.py  (Flask-style HTTP server, :8000)
    ├── /psychosocial_dashboard.html   (supervisor dashboard, historical + live)
    ├── /mobile                        (worker-facing mobile app, new this cycle)
    └── /api/frustration/latest, /api/posture/latest, /api/dashboard-data

 Polar H10 (raw Ax/Ay/Az via Web Bluetooth, browser-side)
          │  POST /api/posture/reading
          ▼
 posture_live_bridge.py → posture_dbr.py (DBR) + posture_risk_forecast_model.joblib (ML)
          │  posture_feedback.py (3-consecutive-High voice-feedback trigger)
          ▼
 tts_utils.py (Kokoro-82M, offline neural TTS) — spoken on the host machine
    + mobile app speaks the same text via the browser's Web Speech API
```

### Hardware, sensors, software
- **Empatica EmbracePlus** wristband — EDA, skin temperature, pulse rate, SCR,
  heart rate, RMSSD, SDNN, aggregated per minute and uploaded to an Empatica-managed
  S3 bucket.
- **Polar H10** chest strap — raw tri-axial accelerometer (Ax/Ay/Az), streamed live
  over Bluetooth Low Energy directly to a browser tab (Web Bluetooth), no companion
  app.
- **Software:** Python 3.11, Flask-style HTTP servers, scikit-learn (Logistic
  Regression, SVM), pandas/numpy, boto3 (S3), Kokoro-82M (offline neural TTS, via
  `kokoro` + `soundfile`), vanilla HTML/CSS/JS on the frontend (no build step).

### Data acquisition and preprocessing
- **Wristband path:** Empatica's Care app uploads per-minute aggregate CSVs to S3;
  `avro_stream_poller_with_ml.py` polls S3, resolves the active participant and the
  newest file per signal, and replays every new minute (oldest first) into the
  predictor so a batched upload never silently skips a minute of baseline data.
- **Posture path:** raw accelerometer samples arrive continuously over Bluetooth;
  `posture_dbr.py` calibrates per-session (a neutral pose, then a slight forward
  lean) and decomposes each reading into pitch (forward/back, the severity signal)
  and roll (side-to-side, a cause signal only), windowed for both the rule engine
  and the forecasting model.

---

## 2. Individual Machine Learning Models

### 2.1 Frustration — rules-based (Decision-Based Rule engine)

**This changed this cycle.** Frustration was originally a Logistic Regression
classifier (see "Frustration — legacy ML baseline" below); it has now been
replaced at runtime by a transparent rules engine (`frustration_rules.py` +
`frustration_math.py`), ported and adapted from a peer team's more advanced
implementation and integrated into this codebase's architecture and tests. This
is disclosed, not presented as original novel ML work.

- **Prediction objective:** classify a worker's frustration as Low / Medium /
  High, and attribute *why* (cause), from the Empatica feed.
- **Method:** every signal (EDA, SCR, HR, RMSSD, SDNN) is converted to percent
  change from a personal baseline (the first 3 minutes of the session). Five
  causes — Rework, Schedule Pressure, Equipment, Material Shortage, Poor
  Communication — each have Low/Medium/High threshold tables (transcribed from
  the course's "DBR Frustration" spec sheet); a cause/level matches only when
  every condition for it holds, and the highest-matching level across all five
  causes wins. A cause with no matching level, or no data, yields Low.
- **Input features:** `eda_pct, scr_pct, hr_pct, rmssd_pct, sdnn_pct` (sensor) +
  `repeated_failures, delay_pct, interruptions, waiting_min,
  clarification_requests` (task context, currently defaulted to 0 — no live
  source is wired into the task-context UI yet).
  — **Output:** Low / Medium / High + cause label.
- **Why rules instead of ML for this one:** interpretability (a supervisor sees
  *why* a reading is High, which the Logistic Regression label alone couldn't
  provide) and because it does not depend on the limited/imbalanced labeled
  dataset the legacy model was trained on.
- **Testing:** 17 unit tests (`test_frustration.py`) covering percent-change edge
  cases, baseline freezing, every cause/level combination, and missing-data
  handling.

### 2.2 Frustration — legacy ML baseline (kept for reference, not live)

- **Algorithm:** Logistic Regression (`class_weight="balanced"`, `max_iter=5000`),
  with median imputation + standard scaling in a scikit-learn `Pipeline`.
- **Input features:** `eda_t_minus_1, temp_t_minus_1, eda_t_0, temp_t_0,
  eda_delta_t_0, temp_delta_t_0, minute_index`.
- **Dataset:** 341 samples across 27 labeled sessions (Low/Medium/High), evaluated
  with `GroupKFold` (grouped by source file, so a session's minutes never split
  across train/test).
- **Performance:** **71.0% accuracy**, **macro-F1 0.61**.
- **Confusion matrix:** see `results/stress_model_confusion_matrices.png` (left
  panel) — logged in full in `models/model_metadata.json`.
- The trained artifact (`models/frustration_model.joblib`) is still produced by
  `train_biomarker_models.py` and kept in the repo for comparison, but
  `biomarker_runtime.py` no longer loads it for live predictions.

### 2.3 Mental Demand — ML (unchanged, still live)

- **Algorithm:** Support Vector Machine, RBF kernel, `class_weight="balanced"`,
  `probability=True`, with median imputation + standard scaling.
- **Input features:** `eda, temp, minute_index`.
- **Dataset:** 182 samples across 14 labeled sessions, `GroupKFold` CV.
- **Performance:** **52.2% accuracy**, **macro-F1 0.52**.
- **Confusion matrix:** `results/stress_model_confusion_matrices.png` (right
  panel).
- This model's accuracy is close to chance for a 3-class problem and is reported
  as-is, per the assignment's "no inflated metrics" requirement — it is a
  limitation, discussed in Section 7.

### 2.4 Posture — Decision-Based Rule (real-time)

- **Prediction objective:** classify current posture risk as Low / Medium / High
  in real time from a chest-mounted accelerometer, and attribute a cause (forward
  bending, side bending, twisting, overhead work, static/held position).
- **Method:** a two-pose calibration (neutral, then a slight forward lean) gives
  the rule engine two reference vectors, letting it separate **pitch**
  (forward/back lean — the primary severity signal) from **roll** (side-to-side —
  a secondary, cause-only signal). This single-axis decomposition was a deliberate
  fix over an earlier single omnidirectional-tilt-angle formula, which could not
  tell a forward lean from a side lean (see `PITCH_ROLL_FIX_PLAN.md`).
- **Feedback gating:** High-risk feedback (spoken + on-screen) fires only after
  three consecutive High-risk windows, matching the course-wide spec; Medium never
  triggers spoken feedback.
- **Testing:** unit-tested state machine (`posture_feedback.py`,
  `test_posture_feedback.py`) and geometry/classification tests
  (`test_posture_dbr.py`), independent of any live sensor or model.

### 2.5 Posture — Predictive ML forecasting model

- **Prediction objective:** forecast posture risk (Low/Medium/High) for the
  *next* 1-second window from the current window's forward-lean angle statistics
  — a short-horizon forecast rather than a same-instant classification.
- **Algorithm selection:** Logistic Regression was selected over Random Forest,
  Gradient Boosting, and SVM candidates (12 candidates compared in total — see
  `results/model_comparison.png`).
- **Window size:** 1-second windows outperformed 2-second windows during testing.
- **Validation methodology:** Leave-One-Participant-Out (LOPO) cross-validation
  across 6 participants, so reported performance reflects generalization to an
  unseen worker, not just an unseen window. Any candidate with a train/test
  performance gap above 0.25 was disqualified outright, to screen out models that
  were simply memorizing individual participants.
- **Performance:** **67.9% balanced accuracy**, **72.0% raw accuracy** across 282
  test windows from the 6 participants. Across the three risk classes:
  **precision 0.66, recall 0.68, F1 0.67**. An earlier binary (good vs. bad
  posture) validation model reached **85.6% balanced accuracy**, for comparison.
- **Evaluation artifacts:** `results/model_comparison.png` (all 12 candidates by
  LOPO balanced accuracy), `results/confusion_and_participants.png` (confusion
  matrix + per-participant accuracy), `team2_posture_risk_deliverables/` (write-up
  and tables).
- **Training/forecasting code:** `train_posture_risk_model.py`,
  `posture_ml/windows.py`, `posture_ml/evaluate.py`, `posture_ml/model_specs.py`.

---

## 3. Combined Prediction Model

Two independent risk channels are combined into a single **overall risk score**
(`risk_score.py`) that both the dashboard's trend chart and the voice-feedback
trigger read, by construction, from the same number:

- **Stress** = f(frustration label/confidence), **Cognitive** = f(mental-demand
  label/confidence), **Fatigue** = a weighted blend of whichever of the two is
  currently worse (no dedicated fatigue label exists yet).
- **Overall** = `0.50·stress + 0.18·fatigue + 0.32·cognitive`, banded at 60
  ("Caution") and 78 ("High").
- This score is deliberately a **direct, deterministic function of the
  categorical label**, not a rolling statistical window — an earlier
  rolling-window version let the on-screen chart and the spoken alert disagree by
  a tick or two, since they were computed on different schedules; making both read
  the same precomputed number removed that mismatch entirely.
- **Decision logic / integration methodology:** the frustration DBR engine and the
  mental-demand ML model run independently per minute-level sample inside
  `biomarker_runtime.py`; their two labels feed `risk_score.py`'s formula above.
  Posture is tracked as a **separate** risk channel (it has its own 3-consecutive-
  High gate and its own voice feedback) rather than folded into the same overall
  score, since the assignment's spec treats a sustained bad-posture episode and a
  sustained high-stress episode as two different, independently actionable
  conditions.
- **Individual vs. combined comparison:** see Section 2 for each model's
  standalone metrics; the "combined" output is a score/band, not itself a
  classifier with its own accuracy number to report against a held-out label set
  — **[TEAM TO COMPLETE if the team wants a formal combined-vs-individual
  comparison table; that requires labeled ground truth for the blended score,
  which does not currently exist.]**

---

## 4. Mobile/Web Application & Dashboard

### 4.1 Supervisor dashboard (existing, `psychosocial_dashboard.html`)
Historical + live session browser across Frustration and Mental Demand lanes,
plus a dedicated Posture tab (live Polar H10 connection, calibration flow,
DBR/ML mode toggle, posture trend chart) and a Research tab (closed-loop
check-in statistics). Backed by `serve_dashboard.py` (:8000) and
`live_dashboard_backend.py`, which polls the wristband poller (:7001) and
exposes everything as `/api/dashboard-data`.

### 4.2 Worker-facing mobile app (new this cycle, `mobile_dashboard.html` at `/mobile`)
The supervisor dashboard is deliberately dense (configs, charts, session
history) — not what a worker glancing at their phone mid-shift needs. The
mobile app is a single page, modeled on the Apple Health app's "just tell me my
state" philosophy:

- **One screen, two cards:** a big colored word for Stress (LOW/MEDIUM/HIGH) and
  one for Posture (GOOD/CAUTION/HIGH RISK), each with a one-line cause when one is
  known (e.g. "Likely cause: Equipment trouble").
- **Start Work / End Work** button — arms voice alerts for the session and starts
  a posture session (`/api/posture/session/start`) if one isn't already running.
- **Connection chips** for the wristband and the posture sensor, so a worker can
  see at a glance whether either device is actually live.
- **Spoken alerts**, read aloud on the phone itself via the browser's Web Speech
  API, using the *exact same text* the backend computed (not a re-derived or
  simplified message) — the same `frustration_coach.py` / `posture_feedback.py`
  output that would otherwise only be spoken by the Kokoro TTS engine on whichever
  machine runs the dashboard server.
- **Installable as a home-screen app** (PWA manifest + Apple/standalone meta
  tags), so "Add to Home Screen" gives a full-screen, app-looking icon with no
  browser chrome, with no app-store build or native toolchain involved.
- **Backend reuse, zero duplication:** the mobile app is a pure frontend. It adds
  two small read endpoints (`/api/frustration/latest`, mirroring the posture
  bridge's existing `/api/posture/latest` shape) and reuses the posture
  pairing/streaming JS module (`sensor/posture_entry.js`) unchanged. No model, no
  prediction logic, and no feedback-trigger logic was reimplemented for mobile —
  it is the same backend the supervisor dashboard already uses.

### 4.3 Alerts, feedback, and recommendation systems
- **Frustration:** three-tier escalation (`frustration_coach.py`, new this cycle)
  — a *checkin* message the first time three consecutive High readings occur, a
  *microbreak* message if a second unbroken run of three follows, and a
  *required_break* message for every run after that, worded per-cause where a
  cause is known (5 causes × 3 tiers = 15 distinct messages, plus 3 generic
  fallbacks) and falling back to generic wording otherwise. This mirrors the
  course-wide "3 consecutive High" rule and was adapted from a peer team's
  reference implementation of the same spec.
- **Posture:** single-tier High-risk alert after three consecutive High windows,
  naming the cause before the action line (e.g. "High risk posture detected due
  to forward bending. Unsafe posture detected. Stand upright and reposition.").
- **Stress (legacy, time-based):** `construction_stress_speech.py` +
  `stress_state.py` implement a separate, simpler two-tier escalation (a round-1
  "have some water" message the instant stress first reads High, then a repeat
  reminder every 45 minutes it stays High) — kept running as an optional
  standalone process; the new 3-consecutive-High coach above is the one wired
  into the mobile app and dashboard.
- **Voice engine:** Kokoro-82M, a free offline neural TTS model (~330 MB
  one-time download, no API key, no network dependency per utterance) — chosen
  over a robotic system-voice TTS specifically for natural-sounding delivery in a
  continuously running monitoring loop. The mobile app additionally speaks
  through the browser's own Web Speech API so the alert is audible on the
  worker's own device, not only on whichever machine is running the backend.

### 4.4 Backend/frontend/model integration — verified this cycle
To confirm the newly integrated frustration model and the pre-existing posture
and mental-demand models actually relay correctly end to end (not just compile),
the full stack was run live (`mock_poller.py` -> `serve_dashboard.py`) and every
endpoint was inspected directly:
- `/api/frustration/latest` returned a live rules-based prediction with a
  populated `cause`/`cause_label`, and — after three consecutive High ticks — a
  populated `feedback` object with the correct cause-specific "checkin" text.
- `/api/dashboard-data` (the existing supervisor-dashboard endpoint) carried that
  same `frustrationFeedback` object, confirming the new model's output reaches
  the existing dashboard without any dashboard-side changes.
- `/api/posture/latest`, `/mobile`, `/mobile_manifest.json`, and the reused
  `sensor/posture_entry.js` module all served correctly from the same server.
- The full automated test suite (143 tests, including 28 new tests for the ported
  frustration model and the new voice-feedback coach) passed.

---

## 5. Real-Time System & Closed-Loop Demonstration

### Complete workflow
```
Sensor/Data Acquisition  →  Preprocessing  →  Individual Predictions  →
Combined Model  →  Dashboard/Mobile App  →  Feedback/Alerts  →  Check-in / Retrain
```
1. **Acquisition:** Empatica S3 upload (wristband) / Web Bluetooth stream (Polar
   H10) — both real-time, both running on real hardware when available.
2. **Preprocessing:** per-minute resampling + personal-baseline percent-change
   (wristband); per-session calibration + pitch/roll decomposition (posture).
3. **Individual predictions:** frustration (DBR, real-time), mental demand (SVM,
   real-time), posture (DBR real-time + ML 1-second-ahead forecast).
4. **Combined model:** `risk_score.py`'s deterministic stress/fatigue/cognitive/
   overall blend (frustration + mental demand only; posture stays a separate
   channel — see Section 3).
5. **Dashboard/mobile app:** supervisor dashboard (historical + live) and the new
   worker-facing mobile app, both reading the same backend.
6. **Feedback/alerts:** cause-aware 3-tier frustration coach, 3-consecutive-High
   posture alert, legacy 2-tier time-based stress escalation — all spoken via
   Kokoro TTS server-side and (new) via Web Speech on the worker's own phone.
7. **Check-in / continuous learning:** a quick check-in question (`checkin.py`,
   `checkin_bridge.py`) fires after a High prediction, answers are saved to CSV,
   and `retrain_from_checkins.py` can replay accumulated answers as new training
   rows — preventing the models from going stale after initial deployment.

### Real-time vs. offline components
- **Real-time:** posture DBR classification, frustration DBR classification,
  mental-demand ML inference, combined risk score, all voice feedback, the
  mobile app, the supervisor dashboard's live lane.
- **Offline / batch:** model *training* (`train_biomarker_models.py`,
  `train_posture_model.py`, `train_posture_risk_model.py`) and retraining from
  accumulated check-in answers. `mock_poller.py` additionally provides a fully
  offline, AWS-free scripted demo path for the wristband side when real hardware
  or S3 credentials aren't available in the room.

**[TEAM TO COMPLETE]** — any other pathway's real-time vs. offline breakdown.

---

## 6. Mandatory Video Submissions

**[TEAM TO COMPLETE]** — not recorded as part of this work session. Needed:
- Individual models: frustration DBR + mental-demand ML running live, with
  `results/stress_model_confusion_matrices.png` / `results/model_comparison.png`
  on screen.
- Combined model: a live session showing the blended risk score responding to
  both channels.
- Real-time system: a full closed-loop run — either real Empatica/Polar H10
  hardware, or `mock_poller.py` for the wristband side (clearly labeled as a
  simulation per the assignment's requirement) plus a real or scripted Polar H10
  posture session — through to a spoken alert.
- Mobile/web application: `/mobile` opened on an actual phone over local Wi-Fi,
  Start Work -> live stress/posture cards -> a spoken alert audible from the phone;
  and a separate pass through the supervisor dashboard's tabs.

---

## 7. Testing, Limitations & Future Improvements

### Testing and validation
- 143 automated tests across the whole repo (pytest), including: 17 for the
  frustration DBR math/rules (`test_frustration.py`), 11 for the new cause-aware
  voice coach (`test_frustration_coach.py`), plus pre-existing coverage for
  posture geometry/rules, the posture and stress escalation state machines, the
  check-in system, and the ML training/evaluation pipeline.
- Models were validated with grouped cross-validation (by session for
  frustration/mental-demand, Leave-One-Participant-Out for posture forecasting)
  specifically to avoid a session or participant leaking between train and test.

### Limitations
- **Mental-demand model accuracy (52.2%) is barely above chance** for a 3-class
  problem — reported honestly rather than hidden; more labeled sessions per
  participant would likely help most.
- **Frustration DBR context inputs are not yet wired to a live source**:
  `repeated_failures`, `delay_pct`, `interruptions`, `waiting_min`, and
  `clarification_requests` default to 0/None, which caps the DBR engine at "Low"
  until a supervisor or worker enters them (`task_context.py` exists for this but
  has no UI yet).
- **Web Bluetooth is not supported in iOS Safari** (an Apple/WebKit-wide
  limitation, not something fixable from this codebase). The Polar H10 pairing
  must happen from a Bluetooth-capable browser (desktop Chrome/Edge, or Android
  Chrome); an iPhone can display and speak live results over the same Wi-Fi, but
  cannot be the device that pairs with the sensor. The mobile app detects this and
  shows an explanatory notice rather than a silently broken "Pair" button.
- **The legacy Logistic Regression frustration model's own metrics (71.0%
  accuracy / macro-F1 0.61)** are now historical — the live system no longer uses
  that model — and are reported here for completeness and comparison, not as the
  live system's current behavior.

### Technical challenges and solutions
- Empatica uploads per-minute CSVs in ~10-minute batches; reading only the newest
  row per poll silently skipped minutes and corrupted the frustration baseline —
  fixed by replaying every new minute, oldest first, per poll.
- The dashboard's trend-chart threshold and the spoken-alert trigger used to be
  computed independently on different polling schedules, occasionally
  disagreeing by a tick — fixed by making both read one precomputed,
  deterministic risk score.
- A single omnidirectional tilt angle couldn't distinguish a forward lean from a
  side lean for posture severity — fixed with a calibrated pitch/roll
  decomposition requiring a two-pose setup per session.

### Future improvements
- Wire a real input (supervisor entry, or an inferred signal) into the DBR
  frustration engine's task-context fields so it can reach Medium/High on cause
  categories beyond the sensor-only signals.
- Collect more mental-demand sessions, and consider session-level participant
  grouping consistently across both frustration and mental-demand training (the
  current frustration CV groups by file, which can let the same participant
  appear in both the Active and Passive fold).
- Add the task-context entry fields to the mobile app itself (so a worker/
  supervisor can log a repeated failure or a material wait directly from the
  phone), closing the last gap in the frustration DBR's cause attribution.

---

## 8. Individual Team Contributions

| Name | Responsibilities | Models/Features | Specific contributions |
|---|---|---|---|
| **Gyuwon Lee** | Stress/frustration pipeline, posture pipeline, voice feedback, mobile app, closed-loop check-ins | Frustration (DBR, ported/adapted + legacy LR), Mental Demand (SVM), Posture DBR, Posture risk-forecast (LR), cause-aware voice coach | Built the live wristband + posture biomarker pipelines end to end; integrated an updated rules-based frustration model (with cause attribution) from a peer implementation, including its test suite; built the 3-tier cause-aware voice-feedback coach; built the worker-facing mobile app (`/mobile`) reusing the existing backend and posture Bluetooth pairing; verified live data flow from the new model through to both the mobile app and the existing supervisor dashboard; wrote and ran the automated test suite for all of the above. **Primary focus: the posture risk model** (DBR cause attribution + the LOPO-validated ML forecasting model) — see Sections 2.4–2.5. |

**[TEAM TO COMPLETE]** — add each other member's name, responsibilities, and
specific contributions. Do not fill this in on their behalf without their input.

---

## Final Submission Checklist

- [x] Individual ML model source code (`train_biomarker_models.py`,
      `train_posture_model.py`, `train_posture_risk_model.py`,
      `frustration_rules.py`, `frustration_math.py`) and metrics
      (`models/model_metadata.json`, `results/`).
- [x] Confusion matrices and evaluation graphs
      (`results/stress_model_confusion_matrices.png`,
      `results/model_comparison.png`, `results/confusion_and_participants.png`).
- [x] Combined prediction model and source (`risk_score.py`).
- [ ] Mobile/web application and dashboard **screenshots** — app itself is built
      (`mobile_dashboard.html`, `psychosocial_dashboard.html`); screenshots still
      need to be captured.
- [ ] All mandatory demonstration videos — **[TEAM TO COMPLETE]**, see Section 6.
- [ ] System architecture and workflow diagrams — the text diagram in Section 1
      can be turned into a polished figure; **[TEAM TO COMPLETE]** for a
      presentation-ready version.
- [x] README with setup/execution instructions (`README.md`).
- [ ] Individual team member contributions — **[TEAM TO COMPLETE]**, see
      Section 8.
- [x] Consolidated final technical documentation (this file) — pending assembly
      into the single team PDF with teammates' sections.
