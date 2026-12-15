"""Render the leg-lift and release frames of every clip for a visual check.

Usage (from the project root, needs data/raw_videos):
    python utils/check_events.py                 # all clips -> results/event_check.jpg
    python utils/check_events.py tong_01 brown_01

Each clip shows two tiles: its lift frame and its release frame. If one is wrong,
put the correct video frame numbers in clips.csv (lift_frame, release_frame) and
rerun p1_1.
"""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.keypoints import load_keypoint_table, load_meta, table_to_motion  # noqa: E402
from p1_create_raw_keypoints import video_key  # noqa: E402

SPLIT_DIRS = {"train": "raw_keypoints", "test": "test_keypoints", "ambiguous": "ambiguous_keypoints"}
BONES = [(11, 12), (12, 14), (14, 16), (11, 13), (13, 15), (11, 23), (12, 24), (23, 24),
         (23, 25), (25, 27), (24, 26), (26, 28)]
TILE = 220


def tile(frame, pts, text):
    h, w = frame.shape[:2]
    P = (pts * [w, h]).astype(int)
    for a, b in BONES:
        cv2.line(frame, tuple(P[a]), tuple(P[b]), (0, 255, 255), max(2, w // 300))
    cx, cy = P[[11, 12, 23, 24]].mean(0).astype(int)
    half = int(0.45 * min(h, w))
    x0, y0 = np.clip(cx - half, 0, w - 2 * half), np.clip(cy - half, 0, h - 2 * half)
    t = cv2.resize(frame[y0:y0 + 2 * half, x0:x0 + 2 * half], (TILE, TILE))
    cv2.putText(t, text, (3, 16), 0, 0.45, (0, 255, 0), 1)
    return t


def main():
    clips = pd.read_csv(ROOT / "data" / "clips.csv")
    if len(sys.argv) > 1:
        clips = clips[clips["clip_id"].isin(sys.argv[1:])]
    tiles = []
    for row in clips.itertuples():
        clip_path = ROOT / "data" / SPLIT_DIRS[row.split] / row.label / f"{row.pitcher}__{row.clip_id}.npz"
        lift, release = int(load_meta(clip_path, "lift")), int(load_meta(clip_path, "release"))
        key = video_key(row.source)
        img = table_to_motion(load_keypoint_table(ROOT / "data" / "full_keypoints" / f"{key}.npz"),
                              coords=("img_x", "img_y"), fill_gaps=True)
        cap = cv2.VideoCapture(str(ROOT / "data" / "raw_videos" / f"{key}.mp4"))
        for name, rel in (("lift", lift), ("release", release)):
            k = row.start_frame + rel
            cap.set(cv2.CAP_PROP_POS_FRAMES, k)
            ok, frame = cap.read()
            tiles.append(tile(frame, img[k], f"{row.clip_id} {name} f{k}"))
        cap.release()
    cols = 8
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    out = ROOT / "results" / "event_check.jpg"
    out.parent.mkdir(exist_ok=True)
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    # cv2.imwrite fails silently on non-ASCII paths (Windows), so encode and write bytes.
    out.write_bytes(cv2.imencode(".jpg", sheet)[1].tobytes())
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
