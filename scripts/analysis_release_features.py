"""Analysis: how much arm-slot information is in ONE frame, the release?

The window MLP (p5) sees 30-frame windows and averages them; only the last two of
the five windows contain the release. This script instead takes the 8 arm-slot
angles (utils/features.py) around the detected release only, and classifies each
held-out pitcher with a plain logistic regression (leave-one-pitcher-out, as p5).

Features are standardised inside each fold. C = 1 (scikit-learn default) is the
reported setting; the other C values are a sensitivity check only (picking the best
C on these same folds would overfit the test pitchers).

Caveat: shoulder_tilt was singled out after seeing its correlation with the Statcast
angle on these clips, so its score is optimistic; it is a diagnosis, not a final model.

Output: results/analysis/release_features.csv (correlations and LOPO accuracies)

Usage:
    python scripts/analysis_release_features.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from utils.features import FEATURE_NAMES, arm_slot_features  # noqa: E402
from p1_2_post_processing import N_FRAMES, POST, PRE, preprocess  # noqa: E402

OUT_DIR = ROOT / "results" / "analysis"
RELEASE = int(round((PRE + 1) / (PRE + 1 + POST) * (N_FRAMES - 1)))   # release frame after time norm
AROUND = slice(RELEASE - 3, RELEASE + 1)   # the detector tends to be 1-3 frames late


def lopo_accuracy(X, y, groups, C):
    correct = []
    for g in sorted(set(groups)):
        tr, te = groups != g, groups == g
        model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X[tr], y[tr])
        correct.extend(model.predict(X[te]) == y[te])
    return float(np.mean(correct))


def main():
    clips = pd.read_csv(ROOT / "data" / "clips.csv")
    clips = clips[clips["split"] == "train"].reset_index(drop=True)
    X = np.stack([
        arm_slot_features(preprocess(ROOT / "data" / "raw_keypoints" / r.label / f"{r.pitcher}__{r.clip_id}.npz",
                                     time_norm=True, view_norm=True))[AROUND].mean(axis=0)
        for r in clips.itertuples()])
    y, groups = clips["label"].to_numpy(), clips["pitcher"].to_numpy()

    corr = pd.DataFrame(X * 90, columns=FEATURE_NAMES).corrwith(clips["statcast_arm_angle"], method="spearman")
    print("Spearman correlation with the Statcast arm angle (angles at release):")
    print(corr.round(2).to_string())

    rows = []
    tilt = FEATURE_NAMES.index("shoulder_tilt")
    for C in (0.1, 1.0, 10.0):
        rows.append(dict(C=C, shoulder_tilt_only=lopo_accuracy(X[:, [tilt]], y, groups, C),
                         all_8_angles=lopo_accuracy(X, y, groups, C)))
    acc = pd.DataFrame(rows)
    print(f"\nLeave-one-pitcher-out clip accuracy, logistic regression ({len(clips)} clips, "
          f"{len(set(groups))} pitchers); C = 1 is the reported setting:")
    print(acc.round(2).to_string(index=False))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = pd.concat([corr.rename("spearman_vs_statcast").to_frame().T.assign(kind="correlation"),
                     acc.assign(kind="lopo_accuracy")], ignore_index=True)
    out.to_csv(OUT_DIR / "release_features.csv", index=False)
    print(f"\nShoulder tilt at release by class (deg):")
    for label in ["low", "three_quarter", "overhand"]:
        print(f"  {label:13s}", sorted(np.round(X[y == label, tilt] * 90).astype(int).tolist()))


if __name__ == "__main__":
    main()
