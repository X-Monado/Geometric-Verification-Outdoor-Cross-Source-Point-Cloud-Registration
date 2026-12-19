import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .point_to_plane import anchored_fit
from .surfaces import _Normals
from .yaw_search import seeds


def evidence(e):
    h = e.s.x @ e.basis[2]
    lo, m, hi = np.quantile(h, [0.10, 0.5, 0.90])
    a, b = m - lo, hi - m
    return np.array([min(a, b), max(a, b), 1 if a <= b else -1])


def constrained(e):
    s = e.s
    x = s.x
    y = s.y
    subset = (
        (y[:, 0] > 0.0)
        & (y[:, 0] < 12)
        & (np.abs(y[:, 1]) < 7)
        & (np.abs(y[:, 2]) < 2.5)
    )
    y = y[subset]
    if len(y) < 60 or len(x) < 40:
        return []
    tree = cKDTree(y)
    normal = _Normals(tree, y)
    nv = normal[np.arange(len(y))]
    sign = evidence(e)[2]
    R, t = seeds(x, y, e.basis, count=24)
    keep = slice(0, 24) if sign > 0 else slice(24, None)
    R = R[keep]
    center = np.median(x, axis=0)
    c = R @ center + t[keep]
    ids = np.argsort(e.r, kind="stable")
    ids = ids[np.linspace(0, int(0.98 * (len(x) - 1)), min(len(x), 192), dtype=int)]
    xx = x[ids] - center
    # All initial poses share an upright frame. Yaw and planar shifts remain free.
    initial = c.copy()
    for step in range(15):
        rad = 0.8 if step < 5 else 0.55 if step < 10 else 0.34
        p = xx @ R.transpose(0, 2, 1)
        a = p + c[:, None, :]
        d, j = tree.query(a, distance_upper_bound=rad)
        j = np.minimum(j, len(y) - 1)
        n = nv[j]
        diff = a - y[j]
        residual = (n * diff).sum(2)
        compat = (n * (e.n[ids] @ R.transpose(0, 2, 1))).sum(2) ** 2
        w = (
            ((1 - (np.minimum(d, rad) / rad) ** 2) ** 2)
            * (0.15 + 0.85 * normal.confidence[j])
            * (0.25 + 0.75 * compat)
        )
        w /= 1 + (residual / (rad * 0.32)) ** 2
        tangent = np.stack([-p[:, :, 1], p[:, :, 0], np.zeros_like(p[:, :, 0])], axis=2)
        J = np.concatenate([(tangent * n).sum(2, keepdims=True), n], axis=2)
        JT = (J * w[:, :, None]).transpose(0, 2, 1)
        H = JT @ J
        b = -(JT @ residual[:, :, None])[:, :, 0]
        w *= 0.08
        d0 = (w[:, :, None] * tangent).sum(1)
        H[:, 1:, 1:] += w.sum(1)[:, None, None] * np.eye(3)
        H[:, 0, 0] += ((tangent**2).sum(2) * w).sum(1)
        H[:, 0, 1:] += d0
        H[:, 1:, 0] += d0
        b[:, 0] -= ((tangent * diff).sum(2) * w).sum(1)
        b[:, 1:] -= (diff * w[:, :, None]).sum(1)
        penalty = np.array([0.12, 0.12, 3.0])
        b[:, 1:] -= (c - initial) * penalty
        v = np.linalg.solve(H + np.diag(np.r_[0.06, penalty]), b[:, :, None])[:, :, 0]
        R = Rotation.from_euler("z", v[:, 0]).as_matrix() @ R
        c += v[:, 1:]
        if step in (4, 9, 14):
            values = (
                np.exp(-np.minimum(d, rad) ** 2 / (0.36 * rad**2))
                * (0.25 + 0.75 * compat)
            ).mean(1)
            selected = []
            for i in np.argsort(-values):
                if all(
                    (R[i] * R[k]).sum() < 2.98 or np.linalg.norm(c[i] - c[k]) > 0.25
                    for k in selected
                ):
                    selected.append(i)
                if len(selected) >= {4: 10, 9: 6, 14: 3}[step]:
                    break
            R = R[selected]
            c = c[selected]
            initial = initial[selected]
    out = []
    for r, v in zip(R, c):
        p = np.eye(4)
        p[:3, :3] = r
        p[:3, 3] = v - r @ center
        refined = anchored_fit(
            s.rt, s.y, s.normals, s.normals.confidence, x, p, 0.42, 0.018, 8
        )
        if (refined[:3, :3] * r).sum() > 1 + 2 * np.cos(np.deg2rad(7)):
            p = refined
        out.append(p)
    return out
