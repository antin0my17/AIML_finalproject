"""Step 5: leave-one-pitcher-out cross-validation (LOPO-CV).

With only ~6 pitchers per class, a single train/val split is mostly luck (which
pitchers happen to land in validation). LOPO-CV holds out each pitcher once,
trains on all the others and predicts the held-out pitcher's clips, so every
pitcher is tested exactly once by a model that never saw them. Repeated over a
few random seeds to show how much the result moves with initialisation.

Preprocessing is done here from the clip .npz files (p1_1 output) with
p1_2.preprocess, so several configurations can be compared without rebuilding
data/processed each time. No early stopping: the held-out pitcher is the test
set, so the model of the LAST epoch is used (choosing the best epoch on it would
leak the test result into training).

Clip prediction = mean softmax over the clip's windows (as in p4).

Output (results/cv/):
    <config>_predictions.csv   one row per (seed, held-out clip): probabilities, prediction
    <config>_ambiguous.csv     ambiguous clips predicted by every fold model
    summary.csv                per config: clip accuracy / macro-F1 (mean +- std over seeds),
                               window accuracy

Usage:
    python scripts/p5_cross_validate.py                         # baseline and time_norm
    python scripts/p5_cross_validate.py --configs time_norm --seeds 0 1 2 3 4
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.features import arm_slot_features  # noqa: E402
from utils.keypoints import load_fps, load_meta  # noqa: E402
from p1_2_post_processing import preprocess  # noqa: E402
from p2_create_dataset import SEQ_LENGTH, STRIDE, create_sequences  # noqa: E402
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE  # noqa: E402
from p3_train_cnn import train_cnn  # noqa: E402

CLIPS_CSV = ROOT / "data" / "clips.csv"
LABEL_PATH = ROOT / "data" / "label.json"
CLIP_DIRS = {"train": ROOT / "data" / "raw_keypoints", "ambiguous": ROOT / "data" / "ambiguous_keypoints"}
OUT_DIR = ROOT / "results" / "cv"

# name -> keyword arguments of p1_2.preprocess, plus "inputs":
#   coords   = 99 body-landmark coordinates per frame (default)
#   features = 8 arm-slot angles per frame (utils/features.py)
#   both     = coordinates and angles side by side (107 per frame)
# and "model": mlp (baseline, 30-frame windows, averaged) or cnn (whole 90-frame clip, p3_train_cnn)
# and (experiment 5) "flip_aug": also train on left-right flipped VIDEOS of the training pitchers
# (data/mirror_keypoints/flip, made by analysis_mirror.py: MediaPipe is not mirror-symmetric, so a
# flipped video is a genuinely different sample of the same arm slot, thrown with the other hand);
# "flip_tta": predict the held-out clip as the mean of its original and flipped versions.
# The held-out pitcher's flipped clips are never used for training.
CONFIGS = {
    "baseline": dict(time_norm=False),
    "time_norm": dict(time_norm=True),
    "view_norm": dict(time_norm=True, view_norm=True),   # time norm + body frame + mirrored lefties
    "features": dict(time_norm=True, view_norm=True, inputs="features"),
    "coords_features": dict(time_norm=True, view_norm=True, inputs="both"),
    "cnn_coords": dict(time_norm=True, view_norm=True, model="cnn"),
    "cnn_features": dict(time_norm=True, view_norm=True, inputs="features", model="cnn"),
    "cnn_coords_features": dict(time_norm=True, view_norm=True, inputs="both", model="cnn"),
    "flip_aug": dict(time_norm=True, view_norm=True, flip_aug=True),
    "flip_aug_tta": dict(time_norm=True, view_norm=True, flip_aug=True, flip_tta=True),
}
FLIP_DIR = ROOT / "data" / "mirror_keypoints" / "flip"
TRAIN_ONLY_KEYS = ("model", "flip_aug", "flip_tta")


def make_input(path, config):
    """Preprocess one clip and build the per-frame model input chosen by the config."""
    config = dict(config)
    for key in TRAIN_ONLY_KEYS:
        config.pop(key, None)
    inputs = config.pop("inputs", "coords")
    motion = preprocess(path, **config)
    if inputs == "coords":
        return motion
    feats = arm_slot_features(motion)
    if inputs == "features":
        return feats
    return np.concatenate([motion.reshape(len(motion), -1), feats], axis=1)


SLOWMO_SECONDS = 2.0   # lift->release takes ~0.5-1.4 s in real time; longer = slow motion


def load_clips(labels, config):
    """Return a DataFrame of clips (metadata) and a dict clip_id -> windows (N, 30, 99)."""
    clips = pd.read_csv(CLIPS_CSV)
    clips = clips[clips["split"].isin(CLIP_DIRS)].reset_index(drop=True)
    windows, rows = {}, []
    for row in clips.itertuples():
        path = CLIP_DIRS[row.split] / row.label / f"{row.pitcher}__{row.clip_id}.npz"
        x = make_input(path, config)
        if config.get("model", "mlp") == "cnn":
            seqs = [x.reshape(len(x), -1)]          # the whole clip is one sample
        else:
            seqs = create_sequences(x)
        if not seqs:
            print(f"  Skipped (shorter than {SEQ_LENGTH} frames): {path.name}")
            continue
        windows[row.clip_id] = np.asarray(seqs, dtype=np.float32)
        duration = (load_meta(path, "release") - load_meta(path, "lift")) / load_fps(path)
        rows.append(dict(clip_id=row.clip_id, pitcher=row.pitcher, label=row.label, y=labels[row.label],
                         split=row.split, view=row.view, throws=row.throws,
                         statcast_arm_angle=row.statcast_arm_angle,
                         slowmo=bool(duration > SLOWMO_SECONDS), n_windows=len(seqs)))
    return pd.DataFrame(rows), windows


def train_model(X, y, num_classes, seed, model_type="mlp"):
    if model_type == "cnn":
        return train_cnn(X, y, num_classes, seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = ActionMLP(input_size=X.shape[1] * X.shape[2], num_classes=num_classes)
    loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                        batch_size=BATCH_SIZE, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()
    model.eval()
    return model


def predict_windows(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()


def run_config(name, config, labels, seeds):
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    meta, windows = load_clips(labels, config)
    train_meta = meta[meta["split"] == "train"]
    amb_meta = meta[meta["split"] == "ambiguous"]
    pitchers = sorted(train_meta["pitcher"].unique())
    print(f"\n=== {name} {config}: {len(pitchers)} pitchers, "
          f"{len(train_meta)} train clips, {len(amb_meta)} ambiguous clips")
    print("  windows per class:", train_meta.groupby("label")["n_windows"].sum().to_dict())
    flipped = {}
    if config.get("flip_aug") or config.get("flip_tta"):
        for row in train_meta.itertuples():
            x = make_input(FLIP_DIR / row.label / f"{row.pitcher}__{row.clip_id}.npz", config)
            flipped[row.clip_id] = np.asarray(create_sequences(x), dtype=np.float32)

    pred_rows, amb_rows = [], []
    for seed in seeds:
        for held_out in pitchers:
            tr = train_meta[train_meta["pitcher"] != held_out]
            te = train_meta[train_meta["pitcher"] == held_out]
            sources = [windows] + ([flipped] if config.get("flip_aug") else [])
            X = np.concatenate([src[c] for src in sources for c in tr["clip_id"]])
            y = np.concatenate([np.full(len(src[c]), lab, dtype=np.int64)
                                for src in sources for c, lab in zip(tr["clip_id"], tr["y"])])
            model = train_model(X, y, len(labels), seed, config.get("model", "mlp"))
            for row in te.itertuples():
                p_win = predict_windows(model, windows[row.clip_id])
                p = p_win.mean(axis=0)
                if config.get("flip_tta"):
                    p = (p + predict_windows(model, flipped[row.clip_id]).mean(axis=0)) / 2
                pred_rows.append(dict(row._asdict(), seed=seed,
                                      pred=names[int(p.argmax())],
                                      window_acc=float((p_win.argmax(1) == row.y).mean()),
                                      **{f"p_{n}": float(p[i]) for i, n in enumerate(names)}))
            for row in amb_meta.itertuples():
                p = predict_windows(model, windows[row.clip_id]).mean(axis=0)
                amb_rows.append(dict(row._asdict(), seed=seed, fold=held_out,
                                     **{f"p_{n}": float(p[i]) for i, n in enumerate(names)}))
        acc = np.mean([r["pred"] == r["label"] for r in pred_rows if r["seed"] == seed])
        print(f"  seed {seed}: clip accuracy {acc:.3f}")

    preds = pd.DataFrame(pred_rows).drop(columns=["Index"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preds.to_csv(OUT_DIR / f"{name}_predictions.csv", index=False)
    if amb_rows:
        pd.DataFrame(amb_rows).drop(columns=["Index"]).to_csv(OUT_DIR / f"{name}_ambiguous.csv", index=False)

    per_seed = preds.groupby("seed").apply(lambda g: pd.Series({
        "clip_acc": (g["pred"] == g["label"]).mean(),
        "macro_f1": f1_score(g["label"], g["pred"], labels=names, average="macro", zero_division=0),
        "window_acc": np.average(g["window_acc"], weights=g["n_windows"]),
    }), include_groups=False)
    summary = {"config": name, "n_seeds": len(seeds), "n_pitchers": len(pitchers)}
    for col in per_seed:
        summary[f"{col}_mean"] = per_seed[col].mean()
        summary[f"{col}_std"] = per_seed[col].std(ddof=0)
    print(f"  clip acc {summary['clip_acc_mean']:.3f} +- {summary['clip_acc_std']:.3f}, "
          f"macro-F1 {summary['macro_f1_mean']:.3f} +- {summary['macro_f1_std']:.3f}, "
          f"window acc {summary['window_acc_mean']:.3f}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    print(f"Model: ActionMLP baseline, {EPOCHS} epochs, batch {BATCH_SIZE}, lr {LEARNING_RATE}; "
          f"windows {SEQ_LENGTH} frames, stride {STRIDE}; seeds {args.seeds}")

    summaries = [run_config(name, CONFIGS[name], labels, args.seeds) for name in args.configs]
    summary_path = OUT_DIR / "summary.csv"
    new = pd.DataFrame(summaries)
    if summary_path.exists():   # keep results of configs not rerun this time
        old = pd.read_csv(summary_path)
        new = pd.concat([old[~old["config"].isin(new["config"])], new], ignore_index=True)
    new.to_csv(summary_path, index=False)
    print(f"\nSaved {summary_path}")
    print(new.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
