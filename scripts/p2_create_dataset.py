"""Step 2: build sliding-window train/val datasets.

Input : data/processed/train/<label>/<pitcher>__<clip_id>.npy   (from p1_2)
        data/processed/train_flip/...  left-right flipped videos of the same clips
                                       (experiment 5; used unless --no-flip)
Output: data/dataset/X_train.npy (N, SEQ_LENGTH, 99), y_train.npy,
        X_val.npy, y_val.npy, labels.json, split.json
        X_val_flip.npy, y_val_flip.npy  flips of the validation pitchers: kept OUT of
                                        X_val (validation = real clips only); p3 --final
                                        trains on everything, these included

Labels come from data/label.json (single source of truth), not from folder order.
Train/val are split by PITCHER: all clips of one pitcher go to the same side,
so validation measures generalisation to unseen people, not unseen clips.

Usage:
    python scripts/p2_create_dataset.py            # with flipped clips (final setting)
    python scripts/p2_create_dataset.py --no-flip  # original clips only (baseline)
"""

import argparse

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.keypoints import load_motion  # noqa: E402

INPUT_DIR = ROOT / "data" / "processed" / "train"
FLIP_DIR = ROOT / "data" / "processed" / "train_flip"
LABEL_PATH = ROOT / "data" / "label.json"
OUTPUT_DIR = ROOT / "data" / "dataset"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42


def group_of(path):
    """Pitcher id encoded in the file name by p1_1: <pitcher>__<clip_id>."""
    return path.stem.split("__")[0]


def create_sequences(motion):
    """motion: (T, 33, 3) coordinates or (T, F) features -> list of (SEQ_LENGTH, 99 or F) windows."""
    if not ((motion.ndim == 3 and motion.shape[1:] == (33, 3)) or motion.ndim == 2):
        raise ValueError(f"Invalid motion shape: {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")

    sequences = []
    for start in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE):
        clip = motion[start:start + SEQ_LENGTH]
        sequences.append(clip.reshape(SEQ_LENGTH, -1))
    return sequences


def split_groups(groups, rng):
    """Split a list of pitcher ids into train / val (at least one each)."""
    groups = sorted(groups)
    rng.shuffle(groups)
    if len(groups) < 2:
        raise ValueError(
            "Each class needs clips from at least two different pitchers "
            f"for train/validation splitting (got {groups}).")
    n_val = max(1, round(len(groups) * VAL_RATIO))
    n_val = min(n_val, len(groups) - 1)
    return groups[n_val:], groups[:n_val]


def build_dataset(use_flip=True):
    rng = np.random.default_rng(SEED)
    if use_flip and not FLIP_DIR.exists():
        raise SystemExit(f"{FLIP_DIR} not found: run analysis_mirror.py --extract-only and p1_2, "
                         "or use --no-flip")

    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)

    folders = {p.name for p in INPUT_DIR.iterdir() if p.is_dir()} if INPUT_DIR.exists() else set()
    unknown = folders - set(labels)
    if unknown:
        raise ValueError(f"Folders not in label.json: {unknown}")

    X = {"train": [], "val": [], "val_flip": []}
    y = {"train": [], "val": [], "val_flip": []}
    split_info = {}

    for name, label in sorted(labels.items(), key=lambda kv: kv[1]):
        paths = sorted((INPUT_DIR / name).glob("*.npy"))
        if not paths:
            raise RuntimeError(f"No processed clips for class '{name}' in {INPUT_DIR / name}")

        by_group = defaultdict(list)
        for p in paths:
            by_group[group_of(p)].append(p)
        train_groups, val_groups = split_groups(list(by_group), rng)

        print(f"\nClass {label}: {name}")
        split_info[name] = {}
        for split, groups in [("train", train_groups), ("val", val_groups)]:
            n_clips = n_seq = 0
            n_flip = 0
            for g in groups:
                for path in by_group[g]:
                    sequences = create_sequences(load_motion(path))
                    if not sequences:
                        print(f"  Skipped (shorter than {SEQ_LENGTH} frames): {path.name}")
                        continue
                    X[split].extend(sequences)
                    y[split].extend([label] * len(sequences))
                    n_clips += 1
                    n_seq += len(sequences)
                    flip_path = FLIP_DIR / name / path.name
                    if use_flip and flip_path.exists():
                        flip_seqs = create_sequences(load_motion(flip_path))
                        target = "train" if split == "train" else "val_flip"
                        X[target].extend(flip_seqs)
                        y[target].extend([label] * len(flip_seqs))
                        n_flip += len(flip_seqs)
            split_info[name][split] = sorted(groups)
            print(f"  {split:5s}: {len(groups)} pitchers, {n_clips} clips, {n_seq} windows"
                  + (f" (+{n_flip} flipped windows)" if n_flip else ""))

    if not X["train"] or not X["val"]:
        raise RuntimeError("No valid training or validation sequences were created.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "val_flip"]:
        arr = np.asarray(X[split], dtype=np.float32).reshape(-1, SEQ_LENGTH, 99)
        np.save(OUTPUT_DIR / f"X_{split}.npy", arr)
        np.save(OUTPUT_DIR / f"y_{split}.npy", np.asarray(y[split], dtype=np.int64))
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)
    # Record how the clips were preprocessed, so p4 applies the same steps.
    config_path = INPUT_DIR.parent / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    config.update(seq_length=SEQ_LENGTH, stride=STRIDE, flip_aug=use_flip)
    with open(OUTPUT_DIR / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("\nDataset created successfully!")
    for split in ["train", "val"]:
        print(f"X_{split}: {np.shape(X[split])}  y_{split}: {np.bincount(y[split], minlength=len(labels))}")
    print("Labels:", labels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-flip", action="store_true", help="do not add the flipped clips")
    build_dataset(use_flip=not parser.parse_args().no_flip)
