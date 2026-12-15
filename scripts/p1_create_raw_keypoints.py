"""Step 1: download videos and extract full-video MediaPipe keypoints.

Every video listed in data/clips.csv (column `source`) is processed once:
    YouTube URL      -> downloaded to data/raw_videos/<video_id>.mp4
    local:<file.mp4> -> read from data/raw_videos/<file.mp4> (e.g. your own test videos)
Keypoints for the whole video are saved to data/full_keypoints/<video_key>.npz.
Step 1-1 (p1_1_cut_clips.py) then cuts these into per-pitch clips.

Raw videos are NOT uploaded to GitHub; data/full_keypoints is, so others can
rerun the pipeline from step 1-1 without the videos.

Usage:
    python scripts/p1_create_raw_keypoints.py            # all sources in clips.csv
    python scripts/p1_create_raw_keypoints.py --force    # re-extract existing files

Optional column `crop` in clips.csv ("x0 y0 x1 y1", fractions of the frame) limits
MediaPipe to the pitcher's area when other people are in the shot. After changing
a crop, delete that video's full_keypoints file (or use --force) to re-extract.
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from utils.keypoints import FULL_COLUMNS, save_keypoint_table  # noqa: E402

RAW_VIDEO_DIR = ROOT / "data" / "raw_videos"
FULL_KEYPOINT_DIR = ROOT / "data" / "full_keypoints"
CLIPS_CSV = ROOT / "data" / "clips.csv"


def video_key(source):
    """Stable, ASCII-only file name for a source (YouTube id or local file stem)."""
    if source.startswith("local:"):
        return Path(source[len("local:"):]).stem
    match = re.search(r"(?:v=|youtu\.be/|shorts/)([\w-]{11})", source)
    if not match:
        raise ValueError(f"Cannot parse YouTube id from: {source}")
    return match.group(1)


def get_video(source):
    """Return the local video path for a source, downloading it if needed."""
    if source.startswith("local:"):
        path = RAW_VIDEO_DIR / source[len("local:"):]
        if not path.exists():
            raise FileNotFoundError(f"Local video not found: {path}")
        return path

    path = RAW_VIDEO_DIR / f"{video_key(source)}.mp4"
    if path.exists() and path.stat().st_size > 0:
        return path

    from pytubefix import YouTube

    yt = YouTube(source)
    # Highest-resolution mp4 (video only is fine: audio is not used).
    stream = (yt.streams.filter(file_extension="mp4", type="video")
              .order_by("resolution").desc().first())
    RAW_VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    # Download under a temporary name: a failed download (e.g. HTTP 403) must not
    # leave a broken file that later runs would mistake for the finished video.
    tmp = path.with_suffix(".part")
    tmp.unlink(missing_ok=True)
    stream.download(output_path=str(RAW_VIDEO_DIR), filename=tmp.name)
    tmp.replace(path)
    print(f"Downloaded: {yt.title} ({stream.resolution}, {stream.fps}fps) -> {path.name}")
    return path


def parse_crop(value):
    """'x0 y0 x1 y1' in 0..1 image fractions -> tuple, or None for the full frame."""
    if not isinstance(value, str) or not value.strip():
        return None
    x0, y0, x1, y1 = (float(v) for v in value.split())
    if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
        raise ValueError(f"Invalid crop: {value}")
    return x0, y0, x1, y1


def extract_3d_keypoints(video_path, crop=None, start=0, end=None, flip=False):
    """Run MediaPipe Pose on every frame. Returns a DataFrame (FULL_COLUMNS) and fps.

    crop: (x0, y0, x1, y1) image fractions. MediaPipe tracks only one person, and
    picks whoever is most prominent; cropping to the pitcher's area keeps it from
    locking onto bystanders. img_x / img_y are mapped back to full-frame coordinates.
    start, end: only frames start..end (inclusive); frame numbers stay video frames.
    flip: mirror every frame left-right before MediaPipe (analysis_mirror.py). The
    output then describes the mirrored video: a mirror-image pitcher who throws with
    the other hand; the crop is given in ORIGINAL-frame fractions and mirrored here.
    """
    import mediapipe as mp

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    last = total - 1 if end is None else min(end, total - 1)
    for _ in range(start):          # decode sequentially: seeking is not frame-exact
        cap.grab()
    if flip and crop:
        crop = (1 - crop[2], crop[1], 1 - crop[0], crop[3])

    rows = []
    for frame_idx in tqdm(range(start, last + 1), desc=video_path.name, ascii=True):
        ok, frame = cap.read()
        if not ok:
            break
        if flip:
            frame = cv2.flip(frame, 1)
        x0, y0, x1, y1 = crop or (0, 0, 1, 1)
        if crop:
            h, w = frame.shape[:2]
            frame = frame[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if not res.pose_world_landmarks:
            continue
        for i, (w, im) in enumerate(zip(res.pose_world_landmarks.landmark,
                                        res.pose_landmarks.landmark)):
            rows.append([frame_idx, i, w.x, -w.y, w.z, w.visibility,
                         x0 + im.x * (x1 - x0), y0 + im.y * (y1 - y0)])

    cap.release()
    pose.close()
    return pd.DataFrame(rows, columns=FULL_COLUMNS), fps, total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-extract existing files")
    args = parser.parse_args()

    clips = pd.read_csv(CLIPS_CSV)
    FULL_KEYPOINT_DIR.mkdir(parents=True, exist_ok=True)

    crops = {}
    if "crop" in clips:
        for source, value in zip(clips["source"], clips["crop"]):
            crops.setdefault(source, parse_crop(value))

    for source in clips["source"].unique():
        out_path = FULL_KEYPOINT_DIR / f"{video_key(source)}.npz"
        if out_path.exists() and not args.force:
            print(f"Skip (exists): {out_path.name}")
            continue

        video_path = get_video(source)
        df, fps, total = extract_3d_keypoints(video_path, crops.get(source))
        save_keypoint_table(df, out_path, fps=fps)

        detected = df["frame"].nunique()
        print(f"Saved {out_path.name}: {detected}/{total} frames detected "
              f"({detected / max(total, 1):.0%}), {fps:.2f} fps")


if __name__ == "__main__":
    main()
