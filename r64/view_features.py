import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import transformed


def describe(src, ref, pose, frame, initial):
    # Forward, tangential and plane-normal axes were determined from observations at stage 56.
    p = transformed(src, pose) @ frame
    x, y, z = p.T
    edge = np.quantile(x, [0.002, 0.01, 0.03, 0.06])
    d = x - edge[0]
    feats = list(edge)
    # Angular limits of the observed sector at several ranges, separated by side.
    for lo, hi in [(-0.5, 2), (2, 4), (4, 6), (6, 9), (9, 14), (14, 24), (24, 40)]:
        mask = (d >= lo) & (d < hi)
        for sign in [-1, 1]:
            side = mask & (y * sign > 0)
            n = side.sum()
            if n < 8:
                feats += [0.0] * 12
                continue
            a = y[side] * sign
            depth = d[side]
            h = z[side]
            tail = a - 0.85 * depth
            lim = np.partition(tail, -6)[-6:]
            feats.extend(
                [
                    n / len(x),
                    lim.mean(),
                    lim.std(),
                    *np.quantile(tail, [0.85, 0.95]),
                    *np.quantile(a / (depth + 1.0), [0.5, 0.9, 0.98]),
                    *np.quantile(h, [0.03, 0.12, 0.4, 0.9]),
                ]
            )
    # Geometric evidence of the estimated relative tilt between two near road patches.
    for xyz in [p, ref @ frame]:
        u, v, h = xyz.T
        for lo, hi in [(1, 5), (5, 12), (12, 22)]:
            for l, r in [(-0.85, -0.25), (-0.25, 0.25), (0.25, 0.85)]:
                keep = (u > lo) & (u < hi) & (v > l * u) & (v < r * u)
                if keep.sum() > 8:
                    feats.extend(np.quantile(h[keep], [0.04, 0.15, 0.35]))
                else:
                    feats.extend([0.0] * 3)
    f = np.r_[np.asarray(feats), initial]
    assert len(f) == 358 and np.isfinite(f).all()
    return f.astype(np.float32)


def update(poses, frames, y, active, mode, weight):
    pose = poses.copy()
    local = y[:, :3].copy()
    move = y[:, 3:6].copy()
    if mode == "yaw":
        local[:, :2] = 0
    if mode == "tilt":
        local[:, 2] = 0
    if mode == "translate":
        local[:] = 0
    if mode == "angles":
        move[:] = 0
    local = np.clip(local, [-0.6, -0.6, -2.5], [0.6, 0.6, 2.5])
    move = np.clip(move, [-0.75, -0.45, -0.25], [0.75, 0.45, 0.25])
    local[~active] = 0.0
    move[~active] = 0.0
    rot = Rotation.from_rotvec(
        np.einsum("nij,nj->ni", frames, local) * weight, degrees=True
    ).as_matrix()
    pose[:, :3, :3] = rot @ pose[:, :3, :3]
    # Estimate the origin-centred correction consistently even if rotation is damped.
    if mode == "full":
        offset = y[:, 6:9] * weight
        offset[~active] = 0.0
        pose[:, :3, 3] = np.einsum("nij,nj->ni", rot, poses[:, :3, 3]) + np.einsum(
            "nij,nj->ni", frames, offset
        )
    else:
        pose[:, :3, 3] += np.einsum("nij,nj->ni", frames, move) * weight
    return pose
