"""Ingest raw Empatica-style IMU trials into the posture training CSV schema.

Stages (one function each):
  1. discover_trials        walk IMU Data/<Participant>/{IMU,imu,Imu}/*.zip
  2. anonymize_participants map participant folder names to numeric IDs
  3. extract_and_parse_accel read AD.csv only (accelerometer, in g)
  4. compute_y_pitch        atan2(ax, sqrt(ay^2+az^2)) in degrees, same as
                            posture_live_bridge._legacy_chest_pitch_deg
  5. resample_to_10hz       time-bucketed mean (~208 Hz raw -> 10 Hz)
  6. assign_segment         one segment per trial (no sub-segmentation)
  7. build_combined_csv     existing rows + new rows, with a Condition3 column

PII: participant folder names are only ever written to the gitignored
posture_ml/participant_id_map.json. Never print or log them.

Usage:
    python -m posture_ml.ingest_imu_raw --imu-root "IMU Data" \
        --existing-csv "posture_cleaned(posture_cleaned).csv" \
        --out "posture_cleaned_v2(imu_hardened).csv"
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ACCEL_ENTRY = "AD.csv"
RAW_TO_STANDARD = {"Time [s]": "Timestamp", "X [g]": "ax", "Y [g]": "ay", "Z [g]": "az"}
TARGET_HZ = 10
IMU_SUBFOLDERS = ("IMU", "imu", "Imu")
# Keyword -> normalized condition. Order matters: "without" must be checked
# before anything else because "without exo" also contains "exo".
CONDITION_KEYWORDS = (
    ("without", "without"),
    ("passive", "passive"),
    ("active", "active"),
)
CONDITION3_TO_LEGACY = {"active": "with", "passive": "with", "without": "without"}
ID_MAP_PATH = Path(__file__).resolve().parent / "participant_id_map.json"


def normalize_condition(zip_name: str) -> str:
    lowered = zip_name.lower()
    for keyword, condition in CONDITION_KEYWORDS:
        if keyword in lowered:
            return condition
    raise ValueError(f"Cannot map trial file name to a condition: {zip_name!r}")


def discover_trials(imu_root: str | Path) -> list[dict]:
    """Return [{participant, condition, zip_path}] for every IMU trial zip."""
    root = Path(imu_root)
    trials = []
    for participant_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        # macOS is case-insensitive, so IMU/imu/Imu can resolve to one folder;
        # use only the first spelling that exists to avoid double-counting.
        imu_dir = next(
            (participant_dir / sub for sub in IMU_SUBFOLDERS if (participant_dir / sub).is_dir()), None
        )
        if imu_dir is not None:
            for zip_path in sorted(imu_dir.glob("*.zip")):
                trials.append(
                    {
                        "participant": participant_dir.name,
                        "condition": normalize_condition(zip_path.name),
                        "zip_path": zip_path,
                    }
                )
    return trials


def anonymize_participants(trials: list[dict], id_map_path: str | Path = ID_MAP_PATH, existing_ids=()) -> list[dict]:
    """Attach a numeric participant_id. New IDs continue after the max existing one."""
    id_map_path = Path(id_map_path)
    id_map: dict[str, int] = {}
    if id_map_path.exists():
        id_map = json.loads(id_map_path.read_text(encoding="utf-8"))
    taken = [int(v) for v in id_map.values()] + [int(i) for i in existing_ids]
    next_id = max(taken, default=0) + 1
    for trial in trials:
        name = trial["participant"]
        if name not in id_map:
            id_map[name] = next_id
            next_id += 1
    id_map_path.write_text(json.dumps(id_map, indent=2), encoding="utf-8")
    return [{**t, "participant_id": id_map[t["participant"]]} for t in trials]


def extract_and_parse_accel(zip_path: str | Path) -> pd.DataFrame:
    """Read only AD.csv from the trial zip; return Timestamp, ax, ay, az."""
    with zipfile.ZipFile(zip_path) as zf:
        matches = [n for n in zf.namelist() if Path(n).name == ACCEL_ENTRY]
        if not matches:
            raise ValueError(f"{Path(zip_path).name} has no {ACCEL_ENTRY}")
        with zf.open(matches[0]) as fh:
            df = pd.read_csv(fh)
    missing = set(RAW_TO_STANDARD) - set(df.columns)
    if missing:
        raise ValueError(f"{Path(zip_path).name}: AD.csv missing columns {sorted(missing)}")
    return df.rename(columns=RAW_TO_STANDARD)[["Timestamp", "ax", "ay", "az"]]


def compute_y_pitch(df: pd.DataFrame) -> pd.DataFrame:
    """Add Y_Pitch in degrees, matching posture_live_bridge._legacy_chest_pitch_deg."""
    out = df.copy()
    out["Y_Pitch"] = np.degrees(np.arctan2(out["ax"], np.sqrt(out["ay"] ** 2 + out["az"] ** 2)))
    return out


def resample_to_10hz(df: pd.DataFrame) -> pd.DataFrame:
    """Downsample to ~10 Hz by averaging each 100 ms time bucket."""
    t0 = df["Timestamp"].min()
    bucket = np.floor((df["Timestamp"] - t0) * TARGET_HZ).astype(int)
    grouped = df.groupby(bucket)
    out = pd.DataFrame(
        {"Timestamp": grouped["Timestamp"].mean(), "Y_Pitch": grouped["Y_Pitch"].mean()}
    )
    return out.reset_index(drop=True)


def assign_segment(df: pd.DataFrame, segment: int = 1) -> pd.DataFrame:
    out = df.copy()
    out["Segment"] = segment
    return out


def _trial_to_rows(trial: dict, segment: int) -> pd.DataFrame:
    accel = extract_and_parse_accel(trial["zip_path"])
    pitched = compute_y_pitch(accel)
    resampled = resample_to_10hz(pitched)
    resampled = assign_segment(resampled, segment)
    resampled.insert(0, "Participant", trial["participant_id"])
    resampled["Condition"] = CONDITION3_TO_LEGACY[trial["condition"]]
    resampled["Condition3"] = trial["condition"]
    return resampled


def build_combined_csv(trials: list[dict], output_path: str | Path, existing_csv: str | Path | None = None) -> pd.DataFrame:
    """Write existing rows (Condition3='unknown') plus new IMU trials to output_path."""
    frames = []
    if existing_csv is not None:
        old = pd.read_csv(existing_csv)[["Participant", "Condition", "Segment", "Timestamp", "Y_Pitch"]]
        old["Condition3"] = "unknown"
        frames.append(old)
    segment_counter: dict[tuple, int] = {}
    for trial in trials:
        key = (trial["participant_id"], CONDITION3_TO_LEGACY[trial["condition"]])
        segment_counter[key] = segment_counter.get(key, 0) + 1
        frames.append(_trial_to_rows(trial, segment_counter[key]))
    combined = pd.concat(frames, ignore_index=True)
    combined = combined[["Participant", "Condition", "Segment", "Timestamp", "Y_Pitch", "Condition3"]]
    combined.to_csv(output_path, index=False)
    return combined


def _existing_participant_ids(existing_csv: str | Path) -> list[int]:
    return sorted(int(p) for p in pd.read_csv(existing_csv, usecols=["Participant"])["Participant"].unique())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--imu-root", default="IMU Data")
    parser.add_argument("--existing-csv", default="posture_cleaned(posture_cleaned).csv")
    parser.add_argument("--out", default="posture_cleaned_v2(imu_hardened).csv")
    args = parser.parse_args()

    if Path(args.out).resolve() == Path(args.existing_csv).resolve():
        raise SystemExit("Refusing to overwrite the original CSV; choose a different --out")

    trials = discover_trials(args.imu_root)
    trials = anonymize_participants(trials, existing_ids=_existing_participant_ids(args.existing_csv))
    combined = build_combined_csv(trials, args.out, existing_csv=args.existing_csv)
    print(f"Ingested {len(trials)} trials from {len({t['participant_id'] for t in trials})} participants")
    print(f"Wrote {len(combined)} rows to {args.out}")
    print(combined.groupby("Condition3").size().to_string())


if __name__ == "__main__":
    main()
