"""Analysis: why are slow-motion clips misclassified?

Paradigm Pitching videos show ONE pitch several times: three times in real time,
then about 2x, 4x and 8x slower. Every copy is the same pitch by the same person,
so if a model classifies the real-time copy correctly but the slow copies wrongly,
the failure comes from slow motion itself, not from the pitcher.

For each such pitcher P: train the model on every training clip except P's
(exactly as in the leave-one-pitcher-out CV), then predict every copy of P's pitch.
Also measures how far each slow copy is from the real-time copy after
preprocessing, per body part, to see WHERE slow motion changes the input.

Output: results/analysis/slowmo_copies.csv, slowmo_copies.png, slowmo_joint_diff.csv

Usage:
    python scripts/analysis_slowmo.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.events import detect_events  # noqa: E402
from utils.keypoints import load_fps, load_keypoint_table, table_to_motion  # noqa: E402
from p1_2_post_processing import (create_height_corrected_target, time_normalize,  # noqa: E402
                                  view_normalize)
from p2_create_dataset import create_sequences  # noqa: E402
from p5_cross_validate import CONFIGS, load_clips, predict_windows, train_model  # noqa: E402

OUT_DIR = ROOT / "results" / "analysis"
CONFIG = "view_norm"
SEEDS = [0, 1, 2]
# Replay copies (video frames) found from the hip snapping back to the set position.
# Rogers is left out: his events are set by hand and fail automatically on the copies.
COPIES = {
    "gausman": ("nLlVufLGcLY", [(0, 64), (65, 128), (129, 192), (193, 320), (321, 575), (576, 1214)]),
    "brown": ("2zoLUIBCW2U", [(0, 122), (123, 244), (245, 427), (428, 798), (799, 1772)]),
    "burnes": ("TurIJxTIbwY", [(0, 71), (72, 142), (143, 213), (214, 355), (356, 639), (640, 1347)]),
    "ginkel": ("JYVCTbDKmIE", [(0, 65), (66, 113), (114, 168), (169, 280), (281, 504), (505, 951)]),
    "verlander": ("H5mrUOFf0ME", [(0, 207), (208, 414), (415, 621), (622, 968), (969, 1642), (1643, 3373)]),
    "lawrence": ("lH3Y5ARIheg", [(0, 54), (55, 108), (109, 162), (163, 269), (270, 483), (484, 1017)]),
    "peralta": ("CG4P6_wZsEY", [(0, 66), (67, 131), (132, 196), (197, 326), (327, 585), (586, 1232)]),
    "topa": ("Jy__1OYOB7U", [(0, 64), (65, 128), (129, 192), (193, 320), (321, 576), (577, 1087)]),
}
PARTS = {"throwing arm": [12, 14, 16, 18, 20, 22], "glove arm": [11, 13, 15, 17, 19, 21],
         "torso": [11, 12, 23, 24], "legs": [25, 26, 27, 28, 29, 30, 31, 32], "head": list(range(11))}


def copy_motion(table, a, b, throws):
    clip = table[(table["frame"] >= a) & (table["frame"] <= b)].copy()
    clip["frame"] -= a
    img = table_to_motion(clip, coords=("img_x", "img_y"), fill_gaps=True)
    lift, release = detect_events(img, throws)
    motion = create_height_corrected_target(table_to_motion(clip, fill_gaps=True))
    motion = view_normalize(motion, lift, release, left_handed=(throws == "L"))
    return time_normalize(motion, lift, release), release - lift


def main():
    with open(ROOT / "data" / "label.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    meta, windows = load_clips(labels, CONFIGS[CONFIG])
    train_meta = meta[meta["split"] == "train"]
    clips = pd.read_csv(ROOT / "data" / "clips.csv").drop_duplicates("pitcher").set_index("pitcher")

    rows, diffs = [], []
    for pitcher, (vid, segs) in COPIES.items():
        info = clips.loc[pitcher]
        table = load_keypoint_table(ROOT / "data" / "full_keypoints" / f"{vid}.npz")
        copies = [copy_motion(table, a, b, info["throws"]) for a, b in segs]
        base_d = copies[0][1]
        tr = train_meta[train_meta["pitcher"] != pitcher]
        X = np.concatenate([windows[c] for c in tr["clip_id"]])
        y = np.concatenate([np.full(len(windows[c]), v, dtype=np.int64) for c, v in zip(tr["clip_id"], tr["y"])])
        models = [train_model(X, y, len(labels), s) for s in SEEDS]
        for k, ((motion, d), (a, b)) in enumerate(zip(copies, segs)):
            Xc = np.asarray(create_sequences(motion), dtype=np.float32)
            p = np.mean([predict_windows(m, Xc).mean(axis=0) for m in models], axis=0)
            slow = d / base_d
            rows.append(dict(pitcher=pitcher, label=info["label"], copy=k, frames=f"{a}-{b}",
                             slow_factor=round(slow, 2), pred=names[int(p.argmax())],
                             **{f"p_{n}": float(p[i]) for i, n in enumerate(names)}))
            if k > 0:
                dist = np.linalg.norm(motion - copies[0][0], axis=2)          # (90, 33) metres
                diffs.append(dict(pitcher=pitcher, copy=k, slow_factor=round(slow, 2),
                                  **{part: dist[:, idx].mean() * 100 for part, idx in PARTS.items()}))
        print(f"{pitcher:10s} {info['label']:13s} " + " | ".join(
            f"x{r['slow_factor']:.1f} {r['pred'][:5]} {r['p_' + info['label']]:.2f}"
            for r in rows if r["pitcher"] == pitcher))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUT_DIR / "slowmo_copies.csv", index=False)
    diff = pd.DataFrame(diffs)
    diff.to_csv(OUT_DIR / "slowmo_joint_diff.csv", index=False)

    res["speed"] = np.where(res["slow_factor"] < 1.5, "real time", "slow motion")
    res["correct"] = res["pred"] == res["label"]
    res["p_true"] = [r[f"p_{r['label']}"] for _, r in res.iterrows()]
    print("\nAccuracy / mean P(true class) by speed:")
    print(res.groupby("speed").agg(copies=("correct", "size"), accuracy=("correct", "mean"),
                                   p_true=("p_true", "mean")).round(2).to_string())
    diff["speed"] = np.where(diff["slow_factor"] < 1.5, "real-time repeat", "slow motion")
    print("\nMean distance to the first real-time copy (cm, after preprocessing):")
    print(diff.groupby("speed")[list(PARTS)].mean().round(1).to_string())
    plot(res, names)


def plot(res, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    text, text2, grid = "#191919", "#666666", "#e6e6e6"
    colors = {"overhand": "#257de0", "three_quarter": "#f47230", "low": "#00b894"}
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for pitcher, g in res.groupby("pitcher"):
        g = g.sort_values("copy")
        ax.plot(g["slow_factor"], g["p_true"], color=colors[g["label"].iloc[0]], lw=2, alpha=0.85)
        ax.scatter(g["slow_factor"], g["p_true"], color=colors[g["label"].iloc[0]], s=40,
                   edgecolor="white", linewidth=1.5, zorder=3)
        last = g.iloc[-1]
        ax.text(last["slow_factor"] * 1.05, last["p_true"], pitcher, fontsize=8, va="center", color=text)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16], ["1x\n(real time)", "2x", "4x", "8x", "16x"])
    ax.axhline(1 / len(names), color=text2, ls=":", lw=1)
    ax.text(0.95, 1 / len(names) + 0.02, "chance", color=text2, fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_xlim(0.9, 30)
    ax.set_xlabel("slow-motion factor of the copy (lift->release length / real-time length)", color=text2)
    ax.set_ylabel("P(true class)", color=text2)
    ax.set_title("Same pitch, replayed slower: model trained without that pitcher", color=text, fontsize=10)
    for name, col in colors.items():
        ax.plot([], [], color=col, lw=2, label=name)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "slowmo_copies.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
