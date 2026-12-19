import numpy as np
from scipy.spatial.transform import Rotation

from .plane import flipped, orientation


def vector(r):
    return Rotation.from_matrix(r).as_rotvec(degrees=True)


def observation(src, ref, native, feedback, base, plane=None):
    if plane is None:
        plane = orientation(src, ref, base)
    if flipped(plane) or plane["qr"] < 0.045 or plane["sr"] < 0.2:
        return
    normal = plane["rv"]
    t = base[:3, 3]
    p = src @ base[:3, :3].T + t
    length = np.linalg.norm(p, axis=1)
    direction = (p / np.maximum(length[:, None], 1e-6)).mean(0)
    front = direction - normal * (normal @ direction)
    concentration = np.linalg.norm(front)
    if concentration < 0.66:
        return
    front /= concentration
    side = np.cross(normal, front)
    frame = np.stack([front, side, normal], axis=1)
    # Refine heading from the two extremes of the observed fan.
    x, y, z = (p @ frame).T
    if (x < 0).mean() > 0.1:
        return
    near = (x > 0.5) & (x < 14)
    if near.sum() < 80:
        return
    angle = np.arctan2(y[near], x[near])
    left, right = np.quantile(angle, [0.025, 0.975])
    if right - left < 0.45:
        return
    shift = (left + right) * 0.5
    look = np.cos(shift) * front + np.sin(shift) * side
    frame = np.stack([look, np.cross(normal, look), normal], axis=1)
    x, y, z = (p @ frame).T
    angle = np.arctan2(y, x)
    feat = [
        concentration,
        shift,
        right - left,
        plane["qr"],
        plane["sr"],
        plane["qu"],
        plane["su"],
        *(frame.T @ base[:3, :3] @ plane["sv"]),
    ]
    # Project candidate rotation disagreements and translations into this local frame.
    for A, B in ((native, base), (feedback, base), (native, feedback)):
        rot = vector(A[:3, :3] @ B[:3, :3].T)
        disp = A[:3, 3] - B[:3, 3]
        residual = A[:3, 3] - (A[:3, :3] @ B[:3, :3].T) @ B[:3, 3]
        feat.extend(
            [
                np.linalg.norm(rot),
                np.linalg.norm(disp),
                *(rot @ frame),
                *(disp @ frame),
                *(residual @ frame),
            ]
        )
    edge = np.quantile(x, [0.002, 0.01, 0.03, 0.08, 0.2])
    feat.extend(edge)
    # Cross-range support, near ground and fan width at different depths.
    for lo, hi in [
        (-4.0, 3.0),
        (3.0, 5.0),
        (5.0, 8.0),
        (8.0, 12.0),
        (12.0, 20.0),
        (20.0, 35.0),
    ]:
        mask = (x - edge[0] >= lo) & (x - edge[0] < hi)
        block = []
        if mask.sum() >= 12:
            l, r = np.quantile(y[mask], [0.015, 0.985])
            al, ar = np.quantile(angle[mask], [0.015, 0.985])
            block = [
                (l + r) * 0.5,
                r - l,
                (al + ar) * 0.5,
                ar - al,
                *np.quantile(z[mask], [0.05, 0.15, 0.5]),
            ]
            for sub in [mask & (y < 0), mask & (y >= 0)]:
                block.extend(
                    np.quantile(z[sub], [0.05, 0.2]) if sub.sum() >= 6 else [0.0, 0.0]
                )
        feat.extend([mask.mean(), *(block or [0.0] * 11)])
    # Angular shape and ground asymmetry in the reference neighborhood.
    for cloud in (p, ref):
        a, b, h = (cloud @ frame).T
        for sign in (1, -1):
            mask = (a > 1) & (a < 15) & (b * sign > 0) & (b * sign < 0.8 * a)
            feat.extend(
                np.quantile(h[mask], [0.02, 0.1, 0.3]) if mask.sum() > 15 else [0.0] * 3
            )
    features = np.asarray(feat, np.float32)
    if np.isfinite(features).all():
        return features, frame


def rotate(r, frame, update):
    return Rotation.from_rotvec(frame @ update, degrees=True).as_matrix() @ r
