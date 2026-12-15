"""Step 6: figures for the cross-validation results (p5).

Output (results/cv/):
    confusion_<configs>.png   clip-level confusion matrices, rows = true class,
                              counts summed over seeds, colour = row share
    per_clip_<configs>.png    accuracy of every held-out clip (share of seeds correct)

Usage:
    python scripts/p6_plot_cv.py                          # baseline vs time_norm
    python scripts/p6_plot_cv.py --configs time_norm view_norm
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent.parent
CV_DIR = ROOT / "results" / "cv"
LABEL_PATH = ROOT / "data" / "label.json"

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]      # categorical, fixed order
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
SHORT = {"overhand": "over", "three_quarter": "3/4", "low": "low"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelcolor=TEXT)


def plot_confusion(preds, names, out):
    fig, axes = plt.subplots(1, len(preds), figsize=(3.6 * len(preds), 3.4), squeeze=False)
    for ax, (cfg, p) in zip(axes[0], preds.items()):
        cm = pd.crosstab(p["label"], p["pred"]).reindex(index=names, columns=names, fill_value=0).values
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=9,
                        color="white" if share[i, j] > 0.55 else TEXT)
        acc = (p["pred"] == p["label"]).mean()
        ax.set_title(f"{cfg}  (clip acc {acc:.0%})", color=TEXT, fontsize=10)
        ax.set_xticks(range(len(names)), [SHORT[n] for n in names])
        ax.set_yticks(range(len(names)), [SHORT[n] for n in names])
        ax.set_xlabel("predicted", color=TEXT_2)
        ax.set_ylabel("true", color=TEXT_2)
        ax.tick_params(length=0, labelcolor=TEXT)
        for s in ax.spines.values():
            s.set_visible(False)
    n_seeds = next(iter(preds.values()))["seed"].nunique()
    fig.suptitle(f"Leave-one-pitcher-out, clip-level, counts over {n_seeds} seeds", color=TEXT, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_per_clip(preds, names, out):
    first = next(iter(preds.values()))
    clips = (first.drop_duplicates("clip_id")
             .assign(order=lambda d: d["label"].map({n: i for i, n in enumerate(names)}))
             .sort_values(["order", "clip_id"], ascending=[True, False]))
    ypos = {c: i for i, c in enumerate(clips["clip_id"])}
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(clips) + 1.2))
    offsets = np.linspace(-0.15, 0.15, len(preds))
    for k, (cfg, p) in enumerate(preds.items()):
        acc = p.assign(ok=p["pred"] == p["label"]).groupby("clip_id")["ok"].mean()
        ax.scatter([acc[c] for c in clips["clip_id"]], [ypos[c] + offsets[k] for c in clips["clip_id"]],
                   s=40, color=SERIES[k], edgecolor="white", linewidth=1.5, label=cfg, zorder=3)
    labels = [f"{r.clip_id}{'  (slow-mo)' if r.slowmo else ''}" for r in clips.itertuples()]
    ax.set_yticks(range(len(clips)), labels, fontsize=8)
    # class separators and names
    for name in names:
        rows = [ypos[c] for c in clips.loc[clips["label"] == name, "clip_id"]]
        ax.axhline(max(rows) + 0.5, color=GRID, lw=1)
        ax.text(1.02, np.mean(rows), SHORT[name], transform=ax.get_yaxis_transform(),
                va="center", color=TEXT_2, fontsize=9)
    ax.axvline(1 / len(names), color=TEXT_2, lw=1, ls=":")
    ax.text(1 / len(names), len(clips) - 0.3, " chance", color=TEXT_2, fontsize=8)
    ax.set_xlim(-0.05, 1.05)
    ax.set_xlabel("share of seeds where the held-out clip is classified correctly", color=TEXT_2)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(preds), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=["baseline", "time_norm"])
    args = parser.parse_args()
    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    preds = {c: pd.read_csv(CV_DIR / f"{c}_predictions.csv") for c in args.configs}
    tag = "_vs_".join(args.configs)
    plot_confusion(preds, names, CV_DIR / f"confusion_{tag}.png")
    plot_per_clip(preds, names, CV_DIR / f"per_clip_{tag}.png")
    print("Saved figures to", CV_DIR)


if __name__ == "__main__":
    main()
