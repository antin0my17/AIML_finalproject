"""Find two anchor events in a pitch clip, used for time normalisation.

lift    : frame where the lead knee is highest relative to the hips (leg lift)
release : frame where the throwing hand is furthest forward of the hips along
          the stride direction (≈ ball release / just after it)

Both use 2D image coordinates (img_x, img_y) and need to know the throwing hand.
This works well for side and diagonal views. It FAILS for a straight front view
(the stride goes toward the camera) and for some submarine deliveries, so
clips.csv can override it with hand-checked frames (lift_frame, release_frame).
"""

import numpy as np
from scipy.ndimage import uniform_filter1d

L_HIP, R_HIP, L_SHOULDER, R_SHOULDER = 23, 24, 11, 12
L_KNEE, R_KNEE, L_ANKLE, R_ANKLE, L_WRIST, R_WRIST = 25, 26, 27, 28, 15, 16


def detect_events(img, throws="R"):
    """img: (T, 33, 2) image coords. Returns (lift, release) frame indices.

    release is the moment the throwing hand moves forward FASTEST (the arm whip),
    not the moment it is furthest forward: the hand is far forward twice (just
    after release and again in the follow-through), so "furthest" jumped between
    the two. Smoothing scales with clip length so slow-motion clips (many frames,
    tiny per-frame motion) are smoothed over the same fraction of the delivery.
    """
    hip = (img[:, L_HIP] + img[:, R_HIP]) / 2
    shoulder = (img[:, L_SHOULDER] + img[:, R_SHOULDER]) / 2
    torso = np.median(np.linalg.norm(shoulder - hip, axis=1))
    win = max(3, len(img) // 40)

    # Right-handed pitchers lift the left leg and throw with the right hand.
    knee, ankle, wrist = (L_KNEE, L_ANKLE, R_WRIST) if throws == "R" else (R_KNEE, R_ANKLE, L_WRIST)

    lift_height = uniform_filter1d((hip[:, 1] - img[:, knee, 1]) / torso, win)   # image y points down
    lift = int(np.argmax(lift_height))

    stride_sign = np.sign(img[-1, ankle, 0] - img[lift, ankle, 0]) or 1.0
    forward = uniform_filter1d(stride_sign * (img[:, wrist, 0] - hip[:, 0]) / torso, win)
    speed = np.gradient(forward)
    release = lift + int(np.argmax(speed[lift:]))
    return lift, release
