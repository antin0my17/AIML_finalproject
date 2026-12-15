"""Draw the Statcast arm-angle label rule (data/label_rules.json) over the 2025 MLB
distribution, with every clip in data/clips.csv marked at its season-matched angle.

    python results/pilot/plot_label_rule.py  ->  results/pilot/statcast_arm_angle_label_rule.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
rules = json.loads((ROOT / "data" / "label_rules.json").read_text(encoding="utf-8"))
bands, gaps = rules["bands_deg"], rules["excluded_gaps_deg"]
stat = pd.read_csv(ROOT / "data" / "statcast" / "arm_angles_2025.csv")
angles = stat.loc[stat["n_pitches"] >= 50, "ball_angle"]
clips = pd.read_csv(ROOT / "data" / "clips.csv").drop_duplicates("pitcher")

colors = {"low": "tab:red", "three_quarter": "tab:green", "overhand": "tab:blue"}
fig, ax = plt.subplots(figsize=(10, 3.8))
for name, (lo, hi) in bands.items():
    n = ((angles >= lo) & (angles < hi)).sum()
    ax.axvspan(max(lo, -65), min(hi, 75), color=colors[name], alpha=0.15,
               label=f"{name} [{lo}, {hi}): {n} pitchers ({n / len(angles):.0%})")
ax.hist(angles, bins=range(-65, 76, 2), color="gray")
for row in clips.itertuples():
    style = "-" if row.split == "train" else ":"
    ax.axvline(row.statcast_arm_angle, color="k", ls=style, lw=0.8)
    ax.text(row.statcast_arm_angle, ax.get_ylim()[1] * 0.97, row.pitcher, rotation=90,
            fontsize=7, va="top", ha="right")
gap_txt = ", ".join(f"{a}-{b}" for a, b in gaps)
ax.set_title(f"Label rule: gaps {gap_txt} deg excluded as ambiguous "
             "(solid = train clip, dotted = ambiguous)")
ax.set_xlabel(f"Statcast arm angle (deg), 2025, {len(angles)} pitchers with >=50 pitches; "
              "clip lines use the season-matched angle")
ax.set_ylabel("pitchers")
ax.legend(loc="upper left", fontsize=8)
fig.tight_layout()
out = ROOT / "results" / "pilot" / "statcast_arm_angle_label_rule.png"
fig.savefig(out, dpi=150)
print("Saved", out)
