"""Step 1-2: post-process clip keypoints into (T, 33, 3) motion arrays.

Input : data/raw_keypoints/<label>/*.npz   (train/val pool, from p1_1)
        data/test_keypoints/<label>/*.npz  (test, from p1_1)
        data/ambiguous_keypoints/<label>/*.npz (analysis only, from p1_1)
Output: data/processed/<split>/<label>/<name>.npy
        data/processed/config.json   (settings used; p2 copies it, p4 reads it)

Processing (same function is reused by p4 for prediction):
  1. Fill frames where MediaPipe found no person by linear interpolation,
     so time is not silently compressed when frames are dropped.
  2. Height correction: put the lower foot on the ground (y = 0).
  3. (--time-norm) Time normalisation: the videos mix real time (30/60 fps) and
     slow motion (4-10x), so one frame means very different amounts of motion.
     The span from leg lift to ball release (events from p1_1) is stretched to
     the same number of frames in every clip:
        [lift - PRE * D, release + POST * D] -> N_FRAMES frames,  D = release - lift
     Every clip then also yields the same number of windows in p2.
  4. (--view-norm) Body-frame normalisation: MediaPipe world coordinates are
     hip-centred but keep the CAMERA's orientation, so the same pitch filmed from
     the 3B side and the 1B side gives very different x/z values (the model then
     learns the camera, not the arm slot). Each clip is rotated about the vertical
     axis so the stride direction (stance ankle -> landing ankle after release)
     points to +x, and left-handed pitchers are mirrored (z -> -z, left/right
     landmarks swapped) so the throwing arm is always the "right" arm.

Usage:
    python scripts/p1_2_post_processing.py               # baseline (no time normalisation)
    python scripts/p1_2_post_processing.py --time-norm   # with time normalisation
    python scripts/p1_2_post_processing.py --time-norm --view-norm
    python scripts/p1_2_post_processing.py --vis         # play one result in viser
    python scripts/p1_2_post_processing.py --unity       # also export Unity CSVs
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.keypoints import load_meta, load_motion  # noqa: E402

INPUT_DIRS = {
    "train": ROOT / "data" / "raw_keypoints",
    "test": ROOT / "data" / "test_keypoints",
    "ambiguous": ROOT / "data" / "ambiguous_keypoints",
    # left-right flipped videos of the training clips (experiment 5, made by
    # scripts/analysis_mirror.py --extract-only); p2 adds them to training
    "train_flip": ROOT / "data" / "mirror_keypoints" / "flip",
}
OUT_DIR = ROOT / "data" / "processed"

LEFT_FOOT = 31
RIGHT_FOOT = 32

# Left/right landmark pairs (MediaPipe Pose), swapped when mirroring a left-hander
LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
            (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
L_ANKLE, R_ANKLE = 27, 28

# Time normalisation (--time-norm)
N_FRAMES = 90      # frames per clip after normalisation
PRE = 0.5          # keep 0.5 * D before the leg lift
POST = 0.3         # keep 0.3 * D after release (follow-through)


def create_height_corrected_target(raw_seq):
    """raw_seq: (T,33,3) -> (T,33,3) with the lower foot at y = 0 in every frame."""
    seq = raw_seq.copy()
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq


def time_normalize(motion, lift, release, n_frames=N_FRAMES, pre=PRE, post=POST):
    """Resample [lift - pre*D, release + post*D] to n_frames (linear interpolation).
    Parts of the span outside the clip hold the first / last frame."""
    span = release - lift
    if span <= 0:
        raise ValueError(f"release ({release}) must come after lift ({lift})")
    t = np.clip(np.linspace(lift - pre * span, release + post * span, n_frames), 0, len(motion) - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(motion) - 1)
    w = (t - i0)[:, None, None]
    return (1 - w) * motion[i0] + w * motion[i1]


def view_normalize(motion, lift, release, left_handed=False, post=POST):
    """Rotate about the vertical (y) axis so the stride points to +x; mirror left-handers.

    Stride direction = landing ankle - stance ankle, averaged from release to
    release + post*D, when the front foot is planted (more stable than one frame).
    """
    lift, release = int(round(lift)), int(round(release))
    stance, landing = (L_ANKLE, R_ANKLE) if left_handed else (R_ANKLE, L_ANKLE)
    end = min(len(motion), release + 1 + int(round(post * (release - lift))))
    v = (motion[release:end, landing] - motion[release:end, stance]).mean(axis=0)
    angle = np.arctan2(v[2], v[0])
    out = motion.copy()
    x, z = motion[..., 0], motion[..., 2]
    out[..., 0] = x * np.cos(angle) + z * np.sin(angle)
    out[..., 2] = -x * np.sin(angle) + z * np.cos(angle)
    if left_handed:
        out[..., 2] *= -1
        for a, b in LR_PAIRS:
            out[:, [a, b]] = out[:, [b, a]]
    return out


def preprocess(path, time_norm=False, view_norm=False):
    """Load a clip .npz and apply all post-processing steps. Returns (T,33,3)."""
    motion = create_height_corrected_target(load_motion(path, fill_gaps=True))
    if time_norm or view_norm:
        lift, release = load_meta(path, "lift"), load_meta(path, "release")
        if lift is None or release is None:
            raise ValueError(f"{path.name} has no lift/release events; rerun p1_1")
    if view_norm:
        left = load_meta(path, "left_handed")
        if left is None:
            raise ValueError(f"{path.name} has no handedness; rerun p1_1")
        motion = view_normalize(motion, lift, release, left_handed=bool(left))
    if time_norm:
        motion = time_normalize(motion, lift, release)
    return motion


def export_unity_csv(motion, output_path):
    """motion: (T,33,3) -> Unity-compatible CSV (frame, landmark, x, y, z, visibility)."""
    T, n, _ = motion.shape
    df = pd.DataFrame({
        "frame": np.repeat(np.arange(T), n),
        "landmark": np.tile(np.arange(n), T),
        "x": motion[:, :, 0].ravel(),
        "y": motion[:, :, 1].ravel(),
        "z": motion[:, :, 2].ravel(),
        "visibility": 1.0,
    })
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vis", action="store_true", help="play the last result in viser")
    parser.add_argument("--unity", action="store_true", help="also export Unity CSVs")
    parser.add_argument("--time-norm", action="store_true", help="normalise time between leg lift and release")
    parser.add_argument("--view-norm", action="store_true", help="rotate to the body frame, mirror left-handers")
    args = parser.parse_args()
    config = {"time_norm": args.time_norm, "view_norm": args.view_norm}
    if args.time_norm:
        config.update(n_frames=N_FRAMES, pre=PRE, post=POST)
    print("Config:", config)

    # Rebuild from scratch: clips removed or moved to another split in clips.csv
    # must not linger in data/processed (they would leak into the dataset).
    shutil.rmtree(OUT_DIR, ignore_errors=True)

    last = None
    for split, in_dir in INPUT_DIRS.items():
        paths = sorted(in_dir.glob("*/*.npz"))
        print(f"{split}: {len(paths)} clip files")
        for path in paths:
            label = path.parent.name
            motion = preprocess(path, time_norm=args.time_norm, view_norm=args.view_norm)
            if len(motion) == 0:
                print(f"  Skipped (no detections): {path.name}")
                continue

            out_path = OUT_DIR / split / label / f"{path.stem}.npy"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(out_path, motion.astype(np.float32))
            if args.unity:
                export_unity_csv(motion, out_path.with_suffix(".csv"))
            last = motion

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print("Done processing all keypoint files.")

    if args.vis and last is not None:
        from utils.viser_test import PoseViser
        PoseViser(fps=30).play_sequence(last)


if __name__ == "__main__":
    main()
