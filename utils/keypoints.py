"""Shared helpers for loading MediaPipe keypoint files.

Keypoint .npz files store one row per (frame, landmark):
    frame, landmark, x, y, z, visibility[, img_x, img_y]

x, y, z      : MediaPipe pose_world_landmarks (metres, hip-centred, y flipped up)
img_x, img_y : MediaPipe pose_landmarks (normalised image coords, y down).
               Older files from the course template have only the first 6 columns.

Frames where no person was detected have no rows, so frame numbers can have gaps.
"""

from pathlib import Path

import numpy as np
import pandas as pd

BASE_COLUMNS = ["frame", "landmark", "x", "y", "z", "visibility"]
FULL_COLUMNS = BASE_COLUMNS + ["img_x", "img_y"]
N_LANDMARKS = 33


def load_keypoint_table(path):
    """Load a keypoint .npz as a DataFrame (6 or 8 columns)."""
    data = np.load(path, allow_pickle=True)["data"]
    if data.size == 0:
        return pd.DataFrame(columns=FULL_COLUMNS)
    columns = FULL_COLUMNS if data.shape[1] == len(FULL_COLUMNS) else BASE_COLUMNS
    df = pd.DataFrame(data, columns=columns)
    df["frame"] = df["frame"].astype(int)
    df["landmark"] = df["landmark"].astype(int)
    return df


def save_keypoint_table(df, path, fps=None, **meta):
    """Save a keypoint table; fps and other scalar metadata (e.g. lift, release)
    are stored as extra arrays in the same .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fps is not None:
        meta["fps"] = fps
    extra = {k: np.float64(v) for k, v in meta.items() if v is not None}
    np.savez(path, data=df.to_numpy(dtype=np.float64), **extra)


def load_meta(path, key):
    """Scalar metadata stored with the keypoints (e.g. 'fps', 'lift'), or None."""
    with np.load(path, allow_pickle=True) as f:
        return float(f[key]) if key in f.files else None


def load_fps(path):
    """Video frame rate stored with the keypoints, or None for older files."""
    return load_meta(path, "fps")


def table_to_motion(df, coords=("x", "y", "z"), fill_gaps=False):
    """Convert a keypoint table to an array of shape (T, 33, len(coords)).

    fill_gaps=False : only detected frames, stacked in order (course baseline).
    fill_gaps=True  : one entry per frame number from 0 to the last detection,
                      so index t is frame t of the clip; missing frames are
                      linearly interpolated (edges are held constant).
    """
    coords = list(coords)
    frames = np.sort(df["frame"].unique())
    if len(frames) == 0:
        return np.zeros((0, N_LANDMARKS, len(coords)))

    pivot = df.pivot(index="frame", columns="landmark", values=coords)
    pivot = pivot.reindex(columns=pd.MultiIndex.from_product([coords, range(N_LANDMARKS)]))

    if fill_gaps:
        pivot = pivot.reindex(range(0, frames[-1] + 1)).interpolate(
            method="linear", limit_direction="both")

    values = pivot.to_numpy(dtype=np.float64)              # (T, C*33)
    return values.reshape(len(pivot), len(coords), N_LANDMARKS).transpose(0, 2, 1)


def load_motion(path, fill_gaps=False):
    """Load (T, 33, 3) world-coordinate motion from a .npy or .npz file."""
    path = Path(path)
    if path.suffix == ".npy":
        motion = np.load(path)
        if motion.ndim == 3 and motion.shape[1:] == (N_LANDMARKS, 3):
            return motion
        raise ValueError(f"Invalid processed data shape: {motion.shape}")
    if path.suffix == ".npz":
        return table_to_motion(load_keypoint_table(path), fill_gaps=fill_gaps)
    raise ValueError(f"Unsupported file type: {path}")
