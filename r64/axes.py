import numpy as np

from .view_features import update


def correct(poses, frame, use, old, balanced, ridge, policy):
    kind, angular, trans = policy
    # Keep the grouped probability checks outside the estimator. Compare in local angular units.
    Or = np.clip(old[:, :3], [-0.6, -0.6, -2.5], [0.6, 0.6, 2.5])
    correction = np.zeros_like(old)
    correction[:, :3] = 0.5 * Or
    R = balanced[:, :3]
    L = ridge[:, :3]
    scales = np.array([0.18, 0.18, 0.6])
    consensus = (R * Or > 0) & (L * Or > 0)
    quality = 1 / (1 + ((R - L) / scales) ** 2)
    if kind == "hold":
        change = np.zeros_like(R)
    elif kind == "reinforce":
        change = (
            consensus * quality * (np.median(np.stack([R, L, Or]), axis=0) - 0.5 * Or)
        )
    elif kind == "protect":
        change = np.where(consensus, quality * (0.5 * R), -0.25 * Or)
    elif kind == "heading":
        change = (
            consensus * quality * (np.median(np.stack([R, L, Or]), axis=0) - 0.5 * Or)
        )
        change[:, :2] = 0
    elif kind == "tilt":
        change = consensus * quality * (R - 0.5 * Or)
        change[:, 2] = 0
    else:
        raise ValueError(kind)
    correction[:, :3] += angular * np.clip(change, -scales, scales)
    # No additional rotation-dependent translation correction. Use a predictor in metric units.
    wt = trans / (1 + ((ridge[:, 6:] - old[:, 6:]) / np.array([0.35, 0.14, 0.1])) ** 2)
    correction[:, 6:] = 0.5 * old[:, 6:] + wt * (ridge[:, 6:] - 0.5 * old[:, 6:])
    return update(poses, frame, correction, use, "full", 1.0)
