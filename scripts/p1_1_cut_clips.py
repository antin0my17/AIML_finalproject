"""Step 1-1: cut full-video keypoints into one clip per pitch.

A single YouTube video usually mixes several pitches, camera cuts (side / back /
broadcast) and graphics. In the broadcast view MediaPipe often tracks the batter
instead of the pitcher. So each usable pitch is listed by hand in data/clips.csv:

    clip_id      unique name, e.g. yesavage_01
    source       YouTube URL or local:<file.mp4>   (same as in p1)
    start_frame  first frame of the pitch (inclusive)
    end_frame    last frame of the pitch (inclusive)
    label        overhand / three_quarter / low    (must exist in data/label.json)
    pitcher      person id; train/val are split by pitcher, not by clip
    throws       R or L
    view         side / front / back / ...
    split        train (train+val pool), test (never used for training) or
                 ambiguous (Statcast angle in an excluded gap; kept only for analysis)
    statcast_season, statcast_arm_angle
                 pitcher's Baseball Savant arm angle; the label must fall in the
                 matching band of data/label_rules.json (empty = labelled by eye)
    crop         optional "x0 y0 x1 y1" region for MediaPipe (used by p1)
    lift_frame, release_frame
                 optional video frame numbers of the leg lift and ball release.
                 Empty = detected automatically (utils/events.py); fill them in
                 by hand when detection fails (front view, some submarine clips).
                 Stored in the clip .npz for time normalisation in p1_2.
    note         free text

Output:
    split=train -> data/raw_keypoints/<label>/<pitcher>__<clip_id>.npz
    split=test  -> data/test_keypoints/<label>/<pitcher>__<clip_id>.npz
    split=ambiguous -> data/ambiguous_keypoints/<label>/<pitcher>__<clip_id>.npz
                       (label = nearest class, not checked)

Usage:
    python scripts/p1_1_cut_clips.py
"""

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.events import detect_events  # noqa: E402
from utils.keypoints import load_fps, load_keypoint_table, save_keypoint_table, table_to_motion  # noqa: E402
from p1_create_raw_keypoints import video_key  # noqa: E402

CLIPS_CSV = ROOT / "data" / "clips.csv"
LABEL_PATH = ROOT / "data" / "label.json"
RULES_PATH = ROOT / "data" / "label_rules.json"
FULL_KEYPOINT_DIR = ROOT / "data" / "full_keypoints"
OUT_DIRS = {
    "train": ROOT / "data" / "raw_keypoints",
    "test": ROOT / "data" / "test_keypoints",
    "ambiguous": ROOT / "data" / "ambiguous_keypoints",
}
MIN_DETECTION_RATE = 0.8   # warn if MediaPipe missed more than 20% of a clip


def check_label_rules(clips):
    """Training labels must agree with the Statcast arm-angle bands in label_rules.json."""
    with open(RULES_PATH, encoding="utf-8") as f:
        bands = json.load(f)["bands_deg"]
    problems = []
    for row in clips.itertuples():
        if row.split == "ambiguous":
            continue
        angle = getattr(row, "statcast_arm_angle", float("nan"))
        if pd.isna(angle):
            if row.split == "train":
                print(f"  note: {row.clip_id} has no Statcast arm angle (label set by eye)")
            continue
        lo, hi = bands[row.label]
        if not lo <= angle < hi:
            problems.append(f"{row.clip_id}: {row.label} needs {lo}..{hi} deg, Statcast says {angle}")
    if problems:
        raise ValueError("Labels outside the Statcast bands:\n  " + "\n  ".join(problems))


def clip_events(row, clip):
    """(lift, release, 'manual'|'auto') in clip-relative frames."""
    lift = getattr(row, "lift_frame", float("nan"))
    release = getattr(row, "release_frame", float("nan"))
    if not (pd.isna(lift) or pd.isna(release)):
        lift, release, source = int(lift) - row.start_frame, int(release) - row.start_frame, "manual"
    else:
        img = table_to_motion(clip, coords=("img_x", "img_y"), fill_gaps=True)
        lift, release = detect_events(img, row.throws)
        source = "auto"
    if not 0 <= lift < release <= row.end_frame - row.start_frame:
        raise ValueError(f"{row.clip_id}: bad events lift={lift} release={release} ({source}); "
                         "set lift_frame / release_frame in clips.csv")
    return lift, release, source


def main():
    clips = pd.read_csv(CLIPS_CSV)
    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)

    bad_labels = set(clips["label"]) - set(labels)
    if bad_labels:
        raise ValueError(f"Labels not in label.json: {bad_labels}")
    bad_splits = set(clips["split"]) - set(OUT_DIRS)
    if bad_splits:
        raise ValueError(f"split must be one of {list(OUT_DIRS)}, got: {bad_splits}")
    if clips["clip_id"].duplicated().any():
        raise ValueError(f"Duplicate clip_id: {clips.loc[clips.clip_id.duplicated(), 'clip_id'].tolist()}")
    check_label_rules(clips)

    # Rebuild output folders from scratch so removed clips do not linger.
    for out_dir in OUT_DIRS.values():
        for label in labels:
            shutil.rmtree(out_dir / label, ignore_errors=True)

    tables = {}
    for row in clips.itertuples():
        key = video_key(row.source)
        if key not in tables:
            path = FULL_KEYPOINT_DIR / f"{key}.npz"
            tables[key] = (load_keypoint_table(path), load_fps(path))
        table, fps = tables[key]

        clip = table[(table["frame"] >= row.start_frame) & (table["frame"] <= row.end_frame)].copy()
        clip["frame"] -= row.start_frame

        n_frames = row.end_frame - row.start_frame + 1
        rate = clip["frame"].nunique() / n_frames
        lift, release, source = clip_events(row, clip)
        out_path = OUT_DIRS[row.split] / row.label / f"{row.pitcher}__{row.clip_id}.npz"
        save_keypoint_table(clip, out_path, fps=fps, lift=lift, release=release,
                            left_handed=float(row.throws == "L"))

        warn = "  <-- low detection" if rate < MIN_DETECTION_RATE else ""
        print(f"[{row.split:5s}] {row.label:13s} {out_path.name:32s} "
              f"{n_frames:4d} frames, detected {rate:4.0%}, "
              f"lift {lift:3d} release {release:3d} ({source}){warn}")

    print("\nClips per split / label:")
    print(clips.groupby(["split", "label"]).agg(
        clips=("clip_id", "count"), pitchers=("pitcher", "nunique")).to_string())


if __name__ == "__main__":
    main()
