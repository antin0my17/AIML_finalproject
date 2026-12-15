"""Analysis: does the camera angle explain which held-out clips fail in CV?

Camera angle per clip = angle between the pitcher's stride direction and the image
plane, measured in MediaPipe's raw (camera-aligned) world coordinates:
    0 deg  = pure side view (the stride runs across the image, x axis)
    90 deg = pure front/back view (the stride runs along the camera depth, z axis)
MediaPipe estimates depth (z) from a single image, which is much less reliable than
x / y. Rotating to the body frame (view_norm) cannot undo that: in a front view the
noisy z values simply become the x values.

Output: results/analysis/camera_angle_vs_accuracy.csv / .png

Usage:
    python scripts/analysis_camera.py              # uses results/cv/view_norm_predictions.csv
    python scripts/analysis_camera.py --config time_norm
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.keypoints import load_meta, load_motion  # noqa: E402
from p1_2_post_processing import POST, create_height_corrected_target, L_ANKLE, R_ANKLE  # noqa: E402

OUT_DIR = ROOT / "results" / "analysis"
SIDE_MAX_DEG = 30   # stride within 30 deg of the image plane counts as a side view


def camera_angle(path):
    motion = create_height_corrected_target(load_motion(path, fill_gaps=True))
    lift, release = int(load_meta(path, "lift")), int(load_meta(path, "release"))
    stance, landing = (L_ANKLE, R_ANKLE) if load_meta(path, "left_handed") else (R_ANKLE, L_ANKLE)
    end = min(len(motion), release + 1 + int(round(POST * (release - lift))))
    v = (motion[release:end, landing] - motion[release:end, stance]).mean(axis=0)
    return float(np.degrees(np.arctan2(abs(v[2]), abs(v[0]))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="view_norm")
    args = parser.parse_args()
    preds = pd.read_csv(ROOT / "results" / "cv" / f"{args.config}_predictions.csv")
    preds["correct"] = preds["pred"] == preds["label"]
    clips = preds.groupby(["clip_id", "pitcher", "label", "view", "slowmo"], as_index=False)["correct"].mean()
    clips["camera_angle"] = [
        camera_angle(ROOT / "data" / "raw_keypoints" / r.label / f"{r.pitcher}__{r.clip_id}.npz")
        for r in clips.itertuples()]
    clips["side_view"] = clips["camera_angle"] <= SIDE_MAX_DEG
    clips = clips.sort_values("camera_angle")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clips.round(3).to_csv(OUT_DIR / "camera_angle_vs_accuracy.csv", index=False)
    print(clips.round(2).to_string(index=False))
    print(f"\nAccuracy (share of seeds correct), {args.config}:")
    print(clips.groupby("side_view")["correct"].agg(["mean", "size"]).round(2).to_string())
    print("\nslow-motion clips:", clips.loc[clips["slowmo"], ["clip_id", "camera_angle"]].round(0).values.tolist())
    plot(clips, args.config)


def plot(clips, config):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    text, text2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"overhand": "#257de0", "three_quarter": "#f47230", "low": "#00b894"}
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.axvspan(0, SIDE_MAX_DEG, color="#efefef", zorder=0)
    ax.text(SIDE_MAX_DEG / 2, 1.13, "side view", ha="center", color=text2, fontsize=8)
    for r in clips.itertuples():
        ax.scatter(r.camera_angle, r.correct, s=55 if r.slowmo else 40, color=colors[r.label],
                   marker="D" if r.slowmo else "o", edgecolor="white", linewidth=1.5, zorder=3)
    # name every clip except the cluster of always-correct side views (listed in one note instead)
    stacked = {}
    for r in clips.itertuples():
        if r.side_view and r.correct == 1:
            continue
        key = (round(r.camera_angle / 10), round(r.correct, 1))
        dy = 0.07 * stacked.get(key, 0)
        stacked[key] = stacked.get(key, 0) + 1
        ax.text(r.camera_angle + 1.2, r.correct + 0.04 + dy, r.pitcher, fontsize=7, color=text)
    ok_side = clips.loc[clips["side_view"] & (clips["correct"] == 1), "pitcher"].tolist()
    ax.text(1, 0.7, "always correct (side view):\n" + ", ".join(ok_side), fontsize=7, color=text2, va="top")
    for name, col in colors.items():
        ax.scatter([], [], color=col, s=40, label=name)
    ax.scatter([], [], color=text2, marker="D", s=40, label="slow-motion clip")
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.set_xlim(0, 90)
    ax.set_ylim(-0.1, 1.2)
    ax.set_xlabel("camera angle: 0 = side view, 90 = front/back view (deg)", color=text2)
    ax.set_ylabel("share of seeds correct", color=text2)
    ax.set_title(f"Held-out clip accuracy vs camera angle ({config})", color=text, fontsize=10)
    ax.grid(color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "camera_angle_vs_accuracy.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
