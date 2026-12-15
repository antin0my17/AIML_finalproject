"""Hand-designed arm-slot features (experiment 3).

The label is defined by Statcast's arm angle: the angle of the shoulder->ball line
at release, seen from behind the catcher. Instead of making the model discover
that from 99 raw coordinates, these features measure it (and related posture)
directly, frame by frame.

Expects a BODY-FRAME motion (p1_2 with view_norm): x = stride direction (toward the
plate), y = up, throwing arm = MediaPipe "right" side (left-handers mirrored).

All features are angles in degrees divided by 90, so they sit roughly in [-1, 3]:
    arm_frontal      shoulder->wrist angle in the plane seen from behind the catcher
                     (y-z plane): 0 = sidearm, 1 = straight up. Closest to Statcast.
    arm_elevation    shoulder->wrist elevation above horizontal in 3D
    upper_arm_elev   shoulder->elbow elevation above horizontal in 3D
    shoulder_tilt    throwing shoulder above (+) / below (-) the glove shoulder
    trunk_lateral    trunk lean toward the glove side (+) seen from behind
    trunk_forward    trunk lean toward the plate (+)
    elbow_flexion    angle at the elbow (2 = straight arm)
    abduction        angle between the trunk (pointing down) and the upper arm

Angles use direction vectors only, so they do not depend on body size or camera
distance. They still inherit MediaPipe's depth (z) errors.
"""

import numpy as np

L_SHOULDER, R_SHOULDER, R_ELBOW, R_WRIST, L_HIP, R_HIP = 11, 12, 14, 16, 23, 24
FEATURE_NAMES = ["arm_frontal", "arm_elevation", "upper_arm_elev", "shoulder_tilt",
                 "trunk_lateral", "trunk_forward", "elbow_flexion", "abduction"]


def _elevation(v):
    return np.degrees(np.arctan2(v[:, 1], np.linalg.norm(v[:, [0, 2]], axis=1)))


def _angle_between(a, b):
    cos = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _wrap(deg):
    """Map (-180, 180] to [-90, 270): arm hanging on the throwing side stays near -60,
    arm across the body in the follow-through becomes ~200 instead of jumping to -160."""
    return np.where(deg < -90, deg + 360, deg)


def arm_slot_features(motion):
    """motion: (T, 33, 3) body-frame coordinates -> (T, 8) features."""
    shoulder, elbow, wrist = motion[:, R_SHOULDER], motion[:, R_ELBOW], motion[:, R_WRIST]
    glove_shoulder = motion[:, L_SHOULDER]
    mid_shoulder = (shoulder + glove_shoulder) / 2
    mid_hip = (motion[:, L_HIP] + motion[:, R_HIP]) / 2
    arm, upper, fore = wrist - shoulder, elbow - shoulder, wrist - elbow
    trunk = mid_shoulder - mid_hip
    # throwing side is -z or +z depending on the frame; measure it from the shoulders
    side = np.sign(np.median(shoulder[:, 2] - glove_shoulder[:, 2])) or 1.0

    feats = np.stack([
        _wrap(np.degrees(np.arctan2(arm[:, 1], side * arm[:, 2]))),   # arm_frontal
        _elevation(arm),                                              # arm_elevation
        _elevation(upper),                                            # upper_arm_elev
        _elevation(shoulder - glove_shoulder),                        # shoulder_tilt
        np.degrees(np.arctan2(-side * trunk[:, 2], trunk[:, 1])),     # trunk_lateral
        np.degrees(np.arctan2(trunk[:, 0], trunk[:, 1])),             # trunk_forward
        _angle_between(-upper, fore),                                 # elbow_flexion (180 = straight)
        _angle_between(-trunk, upper),                                # abduction
    ], axis=1)
    return (feats / 90.0).astype(np.float32)
