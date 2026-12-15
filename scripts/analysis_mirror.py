"""Analysis: is the left-hander failure caused by MediaPipe itself?

Cross-validation (view_norm, 27 pitchers) gets 0.55 of right-handed clips right but
only 0.22 of left-handed clips, with the same wrong answer in all five seeds.
The mirroring step in p1_2.view_normalize is exact (mirroring a right-hander's
keypoints and normalising them as a left-hander gives the original back, error 1e-16),
so this script tests the step before it: MediaPipe.

For every training clip the VIDEO is flipped left-right and MediaPipe is run again.
A flipped video shows a mirror-image pitcher throwing with the other hand, so a
right-hander becomes a "fake left-hander" (and the other way round) with the same
true arm slot. If MediaPipe were mirror-symmetric, the flipped clip would give the
same body-frame motion after view_norm, and the same prediction.

Control: the same clips re-extracted WITHOUT flipping, with exactly the same
procedure (MediaPipe started at the clip's first frame). This measures how much
two extractions differ anyway (tracking start, smoothing), so the flip effect can be
compared with that noise floor.

Outputs:
    data/mirror_keypoints/{flip,control}/<label>/<pitcher>__<clip_id>.npz
    results/analysis/mirror_coords.csv     body-frame distance original vs flip / control
    results/analysis/mirror_predictions.csv  held-out predictions: original / flip / control
    results/analysis/mirror_accuracy.png

Usage:
    python scripts/analysis_mirror.py --extract-only   # just the flipped clips (pipeline step)
    python scripts/analysis_mirror.py            # extract (once, ~15 min) and analyse
    python scripts/analysis_mirror.py --seeds 0 1 2
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.keypoints import load_meta, save_keypoint_table  # noqa: E402
from p1_create_raw_keypoints import (RAW_VIDEO_DIR, extract_3d_keypoints, parse_crop,  # noqa: E402
                                     video_key)
from p5_cross_validate import (CONFIGS, LABEL_PATH, load_clips, make_input, predict_windows,  # noqa: E402
                               train_model)
from p2_create_dataset import create_sequences  # noqa: E402

CLIPS_CSV = ROOT / "data" / "clips.csv"
OUT_KP = ROOT / "data" / "mirror_keypoints"
OUT_DIR = ROOT / "results" / "analysis"
CONFIG = "view_norm"


def extract(clips):
    """Flip and control extractions for every train clip (skips existing files)."""
    for row in clips.itertuples():
        video = RAW_VIDEO_DIR / f"{video_key(row.source)}.mp4"
        for kind, flip in (("flip", True), ("control", False)):
            out = OUT_KP / kind / row.label / f"{row.pitcher}__{row.clip_id}.npz"
            if out.exists():
                continue
            table, fps, _ = extract_3d_keypoints(video, parse_crop(row.crop), row.start_frame,
                                                 row.end_frame, flip=flip)
            table["frame"] -= row.start_frame
            # events: copied from the original clip (flipping does not move them in time,
            # and re-detecting would add a second difference besides the flip)
            orig = ROOT / "data" / "raw_keypoints" / row.label / f"{row.pitcher}__{row.clip_id}.npz"
            lift, release = int(load_meta(orig, "lift")), int(load_meta(orig, "release"))
            hand_left = (row.throws == "L") != flip     # flipping swaps the throwing hand
            save_keypoint_table(table, out, fps=fps, lift=lift, release=release,
                                left_handed=float(hand_left))


def coord_distance(clips, config):
    """Mean body-frame joint distance (cm) of flip and control vs the original clip."""
    rows = []
    for row in clips.itertuples():
        name = f"{row.pitcher}__{row.clip_id}.npz"
        orig = make_input(ROOT / "data" / "raw_keypoints" / row.label / name, config)
        r = dict(clip_id=row.clip_id, throws=row.throws, view=row.view)
        for kind in ("flip", "control"):
            m = make_input(OUT_KP / kind / row.label / name, config)
            r[f"{kind}_cm"] = float(np.linalg.norm(m - orig, axis=2).mean() * 100)
        rows.append(r)
    return pd.DataFrame(rows)


def held_out_predictions(clips, config, seeds):
    """Train leave-one-pitcher-out on ORIGINAL clips only; predict the held-out pitcher's
    original, flipped and control clips."""
    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    meta, windows = load_clips(labels, config)
    meta = meta[meta["split"] == "train"]
    extra = {}
    for row in clips.itertuples():
        name = f"{row.pitcher}__{row.clip_id}.npz"
        for kind in ("flip", "control"):
            seqs = create_sequences(make_input(OUT_KP / kind / row.label / name, config))
            extra[(row.clip_id, kind)] = np.asarray(seqs, dtype=np.float32)
    rows = []
    for seed in seeds:
        for held in sorted(meta["pitcher"].unique()):
            tr, te = meta[meta["pitcher"] != held], meta[meta["pitcher"] == held]
            X = np.concatenate([windows[c] for c in tr["clip_id"]])
            y = np.concatenate([np.full(len(windows[c]), v, dtype=np.int64) for c, v in zip(tr["clip_id"], tr["y"])])
            model = train_model(X, y, len(labels), seed)
            for r in te.itertuples():
                for kind, Xc in (("original", windows[r.clip_id]), ("flip", extra[(r.clip_id, "flip")]),
                                 ("control", extra[(r.clip_id, "control")])):
                    p = predict_windows(model, Xc).mean(axis=0)
                    rows.append(dict(clip_id=r.clip_id, pitcher=r.pitcher, throws=r.throws, label=r.label,
                                     seed=seed, kind=kind, pred=names[int(p.argmax())],
                                     p_true=float(p[r.y])))
        print(f"  seed {seed} done")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--extract-only", action="store_true",
                        help="only make the flipped clips (needed by p1_2 / p2 for the final model)")
    args = parser.parse_args()
    clips = pd.read_csv(CLIPS_CSV)
    clips = clips[clips["split"] == "train"].reset_index(drop=True)
    extract(clips)
    if args.extract_only:
        return

    config = CONFIGS[CONFIG]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dist = coord_distance(clips, config)
    dist.to_csv(OUT_DIR / "mirror_coords.csv", index=False)
    print("\nBody-frame distance to the original clip (cm, mean over joints and frames):")
    print(dist.groupby("throws")[["flip_cm", "control_cm"]].mean().round(1).to_string())

    preds = held_out_predictions(clips, config, args.seeds)
    preds.to_csv(OUT_DIR / "mirror_predictions.csv", index=False)
    preds["ok"] = preds["pred"] == preds["label"]
    # the hand the model SEES: flipping swaps it
    preds["seen_hand"] = np.where((preds["kind"] == "flip") == (preds["throws"] == "R"), "L", "R")
    print("\nHeld-out accuracy by version (rows) and original throwing hand (columns):")
    print(preds.pivot_table(index="kind", columns="throws", values="ok", aggfunc="mean").round(2).to_string())
    print("\nHeld-out accuracy by the hand the model sees:")
    print(preds.pivot_table(index="seen_hand", values="ok", aggfunc="mean").round(2).to_string())
    agree = preds.pivot_table(index=["clip_id", "seed"], columns="kind", values="pred", aggfunc="first")
    print(f"\nSame prediction as the original: flip {(agree['flip'] == agree['original']).mean():.2f}, "
          f"control {(agree['control'] == agree['original']).mean():.2f}")


if __name__ == "__main__":
    main()
