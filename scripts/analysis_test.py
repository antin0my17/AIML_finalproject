"""Test-set analysis: the final model on the own test videos (split=test).

Run after p1_2 (data/processed/test) and p3 --final.

Output (results/test/):
    test_predictions.csv     one row per test clip: probabilities, prediction,
                             release-frame angles (shoulder_tilt, upper_arm_elev)
    confusion_test.png       confusion matrix of the test clips
    release_angles.csv       mean release-frame angles per class, train vs test
    test_release_frames.jpg  video frame at the release of each test clip
                             (only if the raw videos are in data/raw_videos/)

Usage:
    python scripts/analysis_test.py
"""

import json
import sys
from importlib import import_module
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.features import FEATURE_NAMES, arm_slot_features  # noqa: E402

p4 = import_module("p4_predict")
OUT_DIR = ROOT / "results" / "test"
CLASSES = ["overhand", "three_quarter", "low"]
SHORT = {"overhand": "over", "three_quarter": "3/4", "low": "low"}
ANGLES = ["shoulder_tilt", "upper_arm_elev"]


def release_index(config):
    """Index of the release frame in a time-normalised clip (see p1_2)."""
    pre, post, n = config["pre"], config["post"], config["n_frames"]
    return round((1 + pre) / (1 + pre + post) * (n - 1))


def release_angles(motion, idx):
    """Mean of the chosen angles over 5 frames around the release (degrees)."""
    feats = arm_slot_features(motion) * 90.0
    window = feats[idx - 2: idx + 3].mean(axis=0)
    return {name: float(window[FEATURE_NAMES.index(name)]) for name in ANGLES}


def plot_confusion(df, path):
    cm = pd.crosstab(df.true, df.pred).reindex(index=CLASSES, columns=CLASSES, fill_value=0).values
    share = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.6 else "black", fontsize=11)
    ax.set_xticks(range(3), [SHORT[c] for c in CLASSES])
    ax.set_yticks(range(3), [SHORT[c] for c in CLASSES])
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (intended)")
    acc = (df.true == df.pred).mean()
    ax.set_title(f"Own test videos (n={len(df)}), clip acc {acc:.0%}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_release_frames(df, clips, path):
    import cv2
    tiles = []
    for _, row in df.iterrows():
        clip = clips.loc[row.clip_id]
        video = ROOT / "data" / "raw_videos" / clip.source[len("local:"):]
        if not video.exists():
            print("raw videos not found, skipping test_release_frames.jpg")
            return
        cap = cv2.VideoCapture(str(video))
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(row.release_frame) + 1)  # detected release is ~1 frame early
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        frame = cv2.resize(frame[int(h * 0.05):, int(w * 0.3):int(w * 0.85)], (330, 340))
        colour = (0, 160, 0) if row.true == row.pred else (0, 0, 220)
        cv2.rectangle(frame, (0, 0), (329, 52), (255, 255, 255), -1)
        cv2.putText(frame, row.clip_id.replace("self_", ""), (6, 20), 0, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(frame, f"pred {SHORT[row.pred]} {row.p_pred:.2f} | tilt {row.shoulder_tilt:.0f}",
                    (6, 44), 0, 0.55, colour, 2, cv2.LINE_AA)
        tiles.append(frame)
    while len(tiles) % 5:
        tiles.append(np.full_like(tiles[0], 255))
    grid = np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)])
    cv2.imencode(".jpg", grid)[1].tofile(str(path))  # imwrite fails on non-ASCII paths


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads(p4.CONFIG_PATH.read_text(encoding="utf-8"))
    labels = json.loads(p4.LABEL_PATH.read_text(encoding="utf-8"))
    id_to_label = {v: k for k, v in labels.items()}
    idx = release_index(config)

    model = p4.ActionMLP(input_size=p4.SEQ_LENGTH * 99, num_classes=len(labels))
    model.load_state_dict(torch.load(p4.FINAL_MODEL, map_location="cpu", weights_only=True))
    model.eval()

    clips = pd.read_csv(ROOT / "data" / "clips.csv").set_index("clip_id")
    rows = []
    for path in sorted(p4.TEST_DIR.glob("*/*.npy")):
        clip_id = path.stem.split("__")[1]
        motion = np.load(path)
        _, avg = p4.predict(model, motion, torch.device("cpu"))
        pred = id_to_label[int(avg.argmax())]
        raw = np.load(ROOT / "data" / "test_keypoints" / path.parent.name / f"{path.stem}.npz")
        rows.append({"clip_id": clip_id, "true": path.parent.name, "pred": pred,
                     "p_pred": float(avg.max()),
                     **{f"p_{id_to_label[i]}": float(p) for i, p in enumerate(avg)},
                     "release_frame": int(raw["release"]), **release_angles(motion, idx)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "test_predictions.csv", index=False)
    print(df.round(2).to_string(index=False))
    print(f"\nClip accuracy: {(df.true == df.pred).mean():.3f} ({(df.true == df.pred).sum()}/{len(df)})")

    # release-frame angles: training pitchers vs own test throws, per class
    summary = []
    for split in ("train", "test"):
        for label in CLASSES:
            for path in sorted((ROOT / "data" / "processed" / split / label).glob("*.npy")):
                summary.append({"split": split, "label": label, **release_angles(np.load(path), idx)})
    summary = pd.DataFrame(summary).groupby(["split", "label"])[ANGLES].agg(["mean", "std", "count"])
    summary.round(1).to_csv(OUT_DIR / "release_angles.csv")
    print("\nRelease-frame angles (deg):\n", summary.round(1))

    plot_confusion(df, OUT_DIR / "confusion_test.png")
    save_release_frames(df, clips, OUT_DIR / "test_release_frames.jpg")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()
