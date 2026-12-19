"""Step 7: demo video of the final model on the unseen test clips.

For every test clip: the throw plays at normal speed with the MediaPipe skeleton;
the prediction appears when the analysed span [lift - PRE*D, release + POST*D] is
over (the model needs the whole span); then the release is replayed in slow motion.
Predictions are computed here from data/test_keypoints with the same code as p4.

The raw test videos are not in the repository. Without them the skeleton is drawn
on a plain background, so the script still runs from the keypoints alone.

Usage:
    python scripts/p7_demo.py                        # data/output/demo.mp4
    python scripts/p7_demo.py --clips low_1 low_4    # only these clips

Needs data/dataset/{labels,config}.json (run p1_2 and p2 first). Uses ffmpeg (H.264)
if it is installed, otherwise OpenCV's mp4v encoder.
"""

import argparse
import json
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.keypoints import load_keypoint_table, load_meta, table_to_motion  # noqa: E402

p4 = import_module("p4_predict")
CLASSES = ["overhand", "three_quarter", "low"]

W, H, VIEW_W, FPS = 1280, 720, 960, 30
CROP_X = 0.12                      # 4:3 crop of the 16:9 video: x from 12% to 87%
SLOW, REPLAY = 3, (12, 9)          # replay speed 1/3, frames before / after the release
BG, FG, MUTED, TRACK = (24, 28, 34), (240, 242, 245), (150, 158, 168), (52, 59, 69)
OK, WRONG, NEUTRAL = (60, 190, 110), (235, 80, 75), (90, 150, 235)

BONES = [(11, 12), (11, 23), (12, 24), (23, 24), (11, 13), (13, 15), (23, 25), (25, 27),
         (27, 31), (24, 26), (26, 28), (28, 32), (0, 11), (0, 12)]
THROWING_ARM = {False: [(12, 14), (14, 16)], True: [(11, 13), (13, 15)]}

FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"


def font(size, bold=False):
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


F_BIG, F_MID, F_TEXT, F_SMALL = font(27, True), font(20, True), font(17), font(14)
F_TITLE, F_LIST = font(46, True), font(34, True)


class Writer:
    """MP4 writer: ffmpeg (H.264) when available, otherwise OpenCV."""

    def __init__(self, path):
        self.n, self.proc, self.cv = 0, None, None
        if shutil.which("ffmpeg"):
            self.proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        else:
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
            if not self.cv.isOpened():
                raise SystemExit(f"Cannot write {path}")

    def write(self, image, repeat=1):
        frame = np.asarray(image)
        for _ in range(repeat):
            if self.proc:
                self.proc.stdin.write(frame.tobytes())
            else:
                self.cv.write(frame[:, :, ::-1])
            self.n += 1

    def close(self):
        if self.proc:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise SystemExit("ffmpeg failed")
        else:
            self.cv.release()


def view(frame, points, left_handed):
    """Cropped video frame (or plain background) with the skeleton, VIEW_W x H, RGB."""
    if frame is None:
        out = np.full((H, VIEW_W, 3), 40, np.uint8)
    else:
        h, w = frame.shape[:2]
        x0 = int(w * CROP_X)
        crop = frame[:, x0:x0 + h * VIEW_W // H]
        out = cv2.cvtColor(cv2.resize(crop, (VIEW_W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    full_w = H * 16 / 9
    xy = [(int(x * full_w - CROP_X * full_w), int(y * H)) for x, y in points]
    arm = THROWING_ARM[left_handed]
    for a, b in [bone for bone in BONES if bone not in arm]:
        cv2.line(out, xy[a], xy[b], (255, 255, 255), 3, cv2.LINE_AA)
    for a, b in arm:
        cv2.line(out, xy[a], xy[b], (255, 140, 0), 6, cv2.LINE_AA)
    for j in sorted({j for bone in BONES + arm for j in bone}):
        cv2.circle(out, xy[j], 5, (30, 90, 200), -1, cv2.LINE_AA)
    return out


def compose(picture, clip, status, show, score):
    """Video on the left, result panel on the right."""
    image = Image.new("RGB", (W, H), BG)
    image.paste(Image.fromarray(picture), (0, 0))
    d = ImageDraw.Draw(image)
    x, right = VIEW_W + 24, W - 24

    d.text((x, 28), f"Test clip {clip['no']} / {clip['total']}", font=F_TEXT, fill=MUTED)
    d.text((x, 72), "TRUE (intended)", font=F_SMALL, fill=MUTED)
    d.text((x, 92), clip["true"], font=F_BIG, fill=FG)

    d.text((x, 158), "PREDICTED", font=F_SMALL, fill=MUTED)
    correct = clip["pred"] == clip["true"]
    colour = OK if correct else WRONG
    if show:
        d.text((x, 178), clip["pred"], font=F_BIG, fill=colour)
        d.rounded_rectangle((x, 224, right, 268), 8, fill=colour)
        d.text(((x + right) // 2, 246), "CORRECT" if correct else "WRONG", font=F_MID, fill=(255, 255, 255), anchor="mm")
    else:
        d.text((x, 178), "...", font=F_BIG, fill=MUTED)

    d.text((x, 312), "CONFIDENCE", font=F_SMALL, fill=MUTED)
    for i, name in enumerate(CLASSES):
        y = 342 + i * 62
        p = clip["probs"][name]
        d.text((x, y), name, font=F_TEXT, fill=FG)
        d.rounded_rectangle((x, y + 26, right, y + 42), 5, fill=TRACK)
        if show:
            d.text((right, y), f"{p:.0%}", font=F_TEXT, fill=FG, anchor="ra")
            if p * (right - x) >= 2:
                bar = colour if name == clip["pred"] else NEUTRAL
                d.rectangle((x, y + 26, x + p * (right - x), y + 42), fill=bar)

    d.text((x, 580), status, font=F_TEXT, fill=FG)
    d.text((x, 660), f"Correct so far: {score[0]} / {score[1]}", font=F_TEXT, fill=MUTED)
    return image


def card(title, lines):
    image = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(image)
    d.text((W // 2, 210), title, font=F_TITLE, fill=FG, anchor="mm")
    for i, line in enumerate(lines):
        d.text((W // 2, 330 + i * 64), line, font=F_LIST, fill=NEUTRAL, anchor="mm")
    return image


def load_model():
    labels = json.loads(p4.LABEL_PATH.read_text(encoding="utf-8"))
    model = p4.ActionMLP(input_size=p4.SEQ_LENGTH * 99, num_classes=len(labels))
    model.load_state_dict(torch.load(p4.FINAL_MODEL, map_location="cpu", weights_only=True))
    model.eval()
    return model, {v: k for k, v in labels.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", nargs="+", help="clip names without 'self_', e.g. low_1 (default: all)")
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "output" / "demo.mp4")
    args = parser.parse_args()

    if not (p4.LABEL_PATH.exists() and p4.CONFIG_PATH.exists()):
        raise SystemExit("data/dataset is missing: run p1_2_post_processing.py and p2_create_dataset.py first.")
    config = json.loads(p4.CONFIG_PATH.read_text(encoding="utf-8"))
    model, id_to_label = load_model()
    sources = pd.read_csv(ROOT / "data" / "clips.csv").set_index("clip_id")["source"]

    paths = [p for c in CLASSES for p in sorted((ROOT / "data" / "test_keypoints" / c).glob("*.npz"))]
    if args.clips:
        paths = [p for p in paths if p.stem.split("__self_")[-1] in args.clips]
    if not paths:
        raise SystemExit("No matching test clips.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = Writer(args.output)
    writer.write(card("Pitching arm slot", CLASSES), repeat=3 * FPS)

    n_correct = 0
    for no, path in enumerate(paths, 1):
        motion = p4.load_clip(path, time_norm=config["time_norm"], view_norm=config["view_norm"])
        _, avg = p4.predict(model, motion, torch.device("cpu"))
        clip = {"no": no, "total": len(paths), "true": path.parent.name,
                "pred": id_to_label[int(avg.argmax())],
                "probs": {id_to_label[i]: float(p) for i, p in enumerate(avg)}}
        correct = clip["pred"] == clip["true"]

        points = table_to_motion(load_keypoint_table(path), coords=("img_x", "img_y"), fill_gaps=True)
        lift, release = int(load_meta(path, "lift")), int(load_meta(path, "release"))
        left_handed = bool(load_meta(path, "left_handed"))
        done = release + round(config["post"] * (release - lift))     # last analysed frame

        video = ROOT / "data" / "raw_videos" / sources[path.stem.split("__")[1]].removeprefix("local:")
        if not video.exists():
            print(f"{video.name} not found: drawing the skeleton only")
        cap = cv2.VideoCapture(str(video)) if video.exists() else None

        replay = []
        for t in range(len(points)):
            ok, frame = cap.read() if cap else (True, None)
            if not ok:
                break
            picture = view(frame, points[t], left_handed)
            if release - REPLAY[0] <= t <= release + REPLAY[1]:
                replay.append(picture)
            show = t >= done
            writer.write(compose(picture, clip, "", show, (n_correct + (show and correct), no - 1 + show)))
        if cap:
            cap.release()
        n_correct += correct
        for picture in replay:
            writer.write(compose(picture, clip, "Release replay (1/3 speed)", True, (n_correct, no)), repeat=SLOW)
        print(f"{'OK' if correct else 'XX'} {path.stem:28s} true={clip['true']:13s} "
              f"pred={clip['pred']:13s} {avg.max():.2f}")

    writer.write(card("Result on unseen test clips", [f"{n_correct} / {len(paths)} correct"]), repeat=3 * FPS)
    writer.close()
    print(f"\nClip accuracy: {n_correct}/{len(paths)} = {n_correct / len(paths):.3f}")
    print(f"Saved {args.output} ({writer.n / FPS:.0f} s)")


if __name__ == "__main__":
    main()
