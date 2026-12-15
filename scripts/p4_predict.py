"""Step 4: predict the pitching arm slot of unseen clips.

Each clip is cut into SEQ_LENGTH-frame windows; the model's softmax outputs are
averaged over all windows to give one clip-level label and confidence.

Usage:
    python scripts/p4_predict.py                         # every clip in data/processed/test
    python scripts/p4_predict.py --input <file.npz|npy>  # one clip
    python scripts/p4_predict.py --input <file> --vis    # also play it in viser
    python scripts/p4_predict.py --input <file> --unity  # also export a Unity CSV

A raw clip .npz (e.g. data/test_keypoints/<label>/x.npz) goes through the same
post-processing as training (p1_2.preprocess, with the settings recorded in
data/dataset/config.json); a .npy is assumed already processed that way.
"""

import argparse
import json
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

# Import the same model and preprocessing used during training
ActionMLP = import_module("p3_train_mlp").ActionMLP
preprocess = import_module("p1_2_post_processing").preprocess
export_unity_csv = import_module("p1_2_post_processing").export_unity_csv
load_motion = import_module("utils.keypoints").load_motion

FINAL_MODEL = ROOT / "checkpoints" / "final_mlp.pth"     # p3 --final (all pitchers)
BASELINE_MODEL = ROOT / "checkpoints" / "best_mlp.pth"   # p3 default (train/val split)
LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
CONFIG_PATH = ROOT / "data" / "dataset" / "config.json"
TEST_DIR = ROOT / "data" / "processed" / "test"

SEQ_LENGTH = 30
STRIDE = 15


def create_sequences(motion):
    """Convert (T, 33, 3) to (N, SEQ_LENGTH, 99)."""
    sequences = [motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
                 for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]
    if not sequences:
        raise ValueError(f"Clip is shorter than {SEQ_LENGTH} frames.")
    return np.asarray(sequences, dtype=np.float32)


def load_clip(path, time_norm=False, view_norm=False):
    path = Path(path)
    if path.suffix == ".npz":
        return preprocess(path, time_norm=time_norm, view_norm=view_norm)
    return load_motion(path)


def predict(model, motion, device):
    """Return (per-window probabilities (N,C), clip-level probabilities (C,))."""
    X = torch.from_numpy(create_sequences(motion)).to(device)
    with torch.no_grad():
        probabilities = torch.softmax(model(X), dim=1)
    return probabilities.cpu().numpy(), probabilities.mean(dim=0).cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, help="one clip (.npz or .npy)")
    parser.add_argument("--vis", action="store_true", help="play the clip in viser")
    parser.add_argument("--unity", action="store_true", help="export a Unity CSV")
    parser.add_argument("--model", type=Path, default=None,
                        help="checkpoint (default: final_mlp.pth if it exists, else best_mlp.pth)")
    args = parser.parse_args()
    model_path = args.model or (FINAL_MODEL if FINAL_MODEL.exists() else BASELINE_MODEL)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    id_to_label = {v: k for k, v in labels.items()}
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}
    time_norm = config.get("time_norm", False)
    view_norm = config.get("view_norm", False)
    print("Model:", model_path.name, "| preprocessing config:", config)

    model = ActionMLP(input_size=SEQ_LENGTH * 99, num_classes=len(labels)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    if args.input:
        paths = [args.input]
    else:
        paths = sorted(TEST_DIR.glob("*/*.npy"))
        if not paths:
            raise SystemExit(f"No test clips in {TEST_DIR}. Run p1_1 and p1_2 first.")

    correct = 0
    for path in paths:
        motion = load_clip(path, time_norm=time_norm, view_norm=view_norm)
        window_probs, avg = predict(model, motion, device)
        pred = id_to_label[int(avg.argmax())]
        true = path.parent.name if path.parent.name in labels else "?"
        correct += pred == true
        probs = "  ".join(f"{id_to_label[i]} {p:.2f}" for i, p in enumerate(avg))
        mark = "" if true == "?" else ("OK " if pred == true else "XX ")
        print(f"{mark}{path.name:40s} true={true:9s} pred={pred:9s} | {probs} "
              f"| {len(window_probs)} windows")

    if len(paths) > 1:
        print(f"\nClip accuracy: {correct}/{len(paths)} = {correct / len(paths):.3f}")

    if args.unity:
        out = ROOT / "data" / "output" / f"{paths[-1].stem}_{pred}.csv"
        export_unity_csv(motion, out)
        print(f"Unity CSV saved: {out}")

    if args.vis:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=30)
        vis.server.gui.add_text("Predicted Action", initial_value=pred, disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(avg.max()), disabled=True)
        vis.play_sequence(motion)


if __name__ == "__main__":
    main()
