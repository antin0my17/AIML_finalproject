import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = np.load(sys.argv[1]); W, I, det, fps = d["world"], d["img"], d["det"], float(d["fps"])
RS, RE, RW, LS, LH, RH = 12, 14, 16, 11, 23, 24
T = len(det); t = np.arange(T)
# arm angle: shoulder->wrist elevation above horizontal (Statcast-style: 0=sidearm, 90=over the top)
v = W[:, RW] - W[:, RS]
arm_w = np.degrees(np.arctan2(v[:, 1], np.hypot(v[:, 0], v[:, 2])))
v2 = I[:, RW] - I[:, RS]
arm_i = np.degrees(np.arctan2(-v2[:, 1], np.abs(v2[:, 0])))
# trunk lateral tilt in image: angle of shoulder line from horizontal
sl = I[:, RS] - I[:, LS]; tilt = np.degrees(np.arctan2(-sl[:, 1], np.abs(sl[:, 0])))
# wrist speed in image, normalised by torso length
torso = np.linalg.norm((I[:, LS]+I[:, RS])/2 - (I[:, LH]+I[:, RH])/2, axis=1)
spd = np.r_[np.nan, np.linalg.norm(np.diff(I[:, RW], axis=0), axis=1)] / torso * fps
segs = [(0, 290, "A side"), (290, 560, "B back"), (560, 775, "C broadcast"), (775, T, "D chart")]
for a, b, n in segs:
    m = det[a:b]; s = spd[a:b].copy(); s[~np.isfinite(s)] = -1
    k = a + int(np.argmax(s))
    print(f"{n:12s} det {m.mean():4.0%} | max wrist speed @ {k} ({spd[k]:.1f} torso/s) "
          f"arm_world {arm_w[k]:6.1f} arm_img {arm_i[k]:6.1f} tilt {tilt[k]:6.1f}")
fig, ax = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
ax[0].plot(t, det, lw=1); ax[0].set_ylabel("detected")
ax[1].plot(t, spd); ax[1].set_ylabel("wrist speed\n(torso/s)"); ax[1].set_ylim(0, 40)
ax[2].plot(t, arm_w, label="world 3D"); ax[2].plot(t, arm_i, label="image 2D", alpha=.7); ax[2].legend(); ax[2].set_ylabel("arm angle (deg)")
ax[3].plot(t, tilt); ax[3].set_ylabel("shoulder tilt (deg)"); ax[3].set_xlabel("frame")
for a_ in ax:
    for a, b, n in segs: a_.axvline(a, c="k", ls=":", lw=.8)
for a, b, n in segs: ax[0].text(a+5, 0.5, n)
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=70)
