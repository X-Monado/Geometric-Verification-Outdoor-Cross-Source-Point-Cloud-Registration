import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .geometry import transformed
from .surfaces import _Normals

LABELS = [
    "base",
    "free_icp",
    "heading",
    "heading_fit",
    "search1",
    "search2",
    "search3",
    "search4",
]


def yaw(p):
    return np.arctan2(p[..., 1, 0], p[..., 0, 0])


def learn(truth):
    # Robust fit of displacement vs heading using only labelled training motions.
    a = yaw(truth)
    D = np.column_stack([np.ones_like(a), np.sin(0.5 * a), 1 - np.cos(a)])
    b = truth[:, :3, 3]
    w = np.ones(len(a))
    for _ in range(8):
        h = (D.T * w) @ D + np.diag([0.01, 0.12, 0.20])
        u = np.linalg.solve(h, (D.T * w) @ b)
        w = 1 / np.maximum(0.4, np.linalg.norm(b - D @ u, axis=1))
    return u


def prior(angle, m):
    a = np.clip(angle, -np.pi * 0.54, np.pi * 0.54)
    return np.stack([np.ones_like(a), np.sin(0.5 * a), 1 - np.cos(a)], axis=-1) @ m


def deviation(pose, model):
    dt = pose[..., :3, 3] - prior(yaw(pose), model)
    tilt = np.arccos(np.clip(pose[..., 2, 2], -1, 1))
    return np.linalg.norm(dt * np.array([1.0, 1.0, 1.9]), axis=-1) + 0.10 * np.maximum(
        0, np.degrees(tilt) - 3
    )


def eligible(src, ref):
    # Dense forward reconstruction, broad 360-degree reference, both near level.
    if len(src) < 8192 or len(ref) < 4096:
        return False
    return bool(
        np.mean(src[:, 0] > 0) > 0.55
        and np.mean(ref[:, 0] < 0) > 0.10
        and np.median(ref[:, 2]) < 0.5
    )


def sample(x, n):
    return x if len(x) <= n else x[np.linspace(0, len(x) - 1, n, dtype=int)]


def road(x):
    a = x[
        (abs(x[:, 1]) < 9) & (abs(x[:, 0]) < 24) & (x[:, 2] > -3.4) & (x[:, 2] < -0.7)
    ]
    if len(a) < 75:
        return np.array([0.0, 0.0, -1.7])
    d = np.column_stack([a[:, :2], np.ones(len(a))])
    coeff = np.array([0.0, 0.0, np.quantile(a[:, 2], 0.3)])
    for _ in range(5):
        w = 1 / (1 + ((d @ coeff - a[:, 2]) / 0.18) ** 2)
        coeff = np.linalg.solve(
            (d.T * w) @ d + np.diag([180.0, 180.0, 0.1]), (d.T * w) @ a[:, 2]
        )
    return np.clip(coeff, [-0.09, -0.09, -2.3], [0.09, 0.09, -1.1])


def elevation(x, c):
    return x[:, 2] - x[:, :2] @ c[:2] - c[2]


def orient(angle, s, r):
    # Relative ground normals define roll and pitch for each yaw hypothesis.
    R = Rotation.from_euler("z", angle).as_matrix()
    ns = np.r_[-s[:2], 1.0]
    nr = np.r_[-r[:2], 1.0]
    w = np.cross(R @ ns, nr)
    return Rotation.from_rotvec(w).as_matrix() @ R


class Cloud:
    def __init__(self, x, y, m):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.m = m
        self.road_x = road(x)
        self.road_y = road(y)
        self.rt = cKDTree(y)
        self.n = _Normals(self.rt, self.y)
        self.h = elevation(x, self.road_x)
        self.mask = (self.h > 0.48) & (self.h < 6) & (np.linalg.norm(x, axis=1) < 52)
        self.obj = self.x[self.mask]
        self.all = sample(self.x, 1500)
        self.rest = sample(self.obj, 1500)
        self.points = np.vstack([self.all, self.rest])
        self.far = sample(self.x[np.linalg.norm(self.x, axis=1) > 25], 1000)
        if len(self.far) < 30:
            self.far = self.all

    def candidates(self, base):
        # A translation seed derived from the current rotation, followed by multiple
        # independently matched headings. Raw motion seeds are controls, never outputs.
        seed = base.copy()
        seed[:3, 3] = prior(yaw(base), self.m)
        angles = np.r_[
            np.deg2rad(np.arange(-96.0, 96.1, 3)),
            yaw(base) + np.deg2rad([-4, -2, 0, 2, 4]),
        ]
        probe = sample(self.obj, 400) if len(self.obj) >= 100 else sample(self.x, 400)
        control = sample(self.x, 140)
        R = orient(angles, self.road_x, self.road_y)
        t = prior(angles, self.m)
        p = np.vstack([probe, control]) @ R.transpose(0, 2, 1) + t[:, None, :]
        d = self.rt.query(p, distance_upper_bound=2.0)[0]
        support = (
            0.6 * np.exp(-((d / 0.9) ** 2)) + 0.4 * np.exp(-((d / 0.4) ** 2))
        ).mean(1)
        ids = []
        for j in np.argsort(-support):
            if all(abs(angles[j] - angles[k]) > np.deg2rad(6) for k in ids):
                ids.append(j)
            if len(ids) == 4:
                break
        seeds = np.tile(np.eye(4), (4, 1, 1))
        seeds[:, :3, :3] = R[ids]
        seeds[:, :3, 3] = t[ids]
        bank = np.concatenate([[base, seed], seeds])
        refined = self.refine(bank)
        return np.concatenate([[base, refined[0], seed], refined[1:]])

    def refine(self, poses):
        p = poses.copy()
        x = sample(self.points, 1100)
        for step in range(9):
            rad = 1.8 if step < 4 else 0.95 if step < 7 else 0.58
            a = x @ p[:, :3, :3].transpose(0, 2, 1) + p[:, None, :3, 3]
            d, j = self.rt.query(a, distance_upper_bound=rad)
            j = np.minimum(j, len(self.y) - 1)
            n = self.n[j]
            diff = a - self.y[j]
            e = (diff * n).sum(2)
            w = (
                (1 - (np.minimum(d, rad) / rad) ** 2) ** 2
                * (0.07 + 0.93 * self.n.confidence[j])
                / (1 + (e / (rad * 0.24)) ** 2)
            )
            J = np.concatenate([np.cross(a, n), n], 2)
            lhs = (w[:, :, None] * J).transpose(0, 2, 1)
            H = lhs @ J
            rhs = -(lhs @ e[:, :, None])[:, :, 0]
            # The control uses weak damping only. The other fits use a soft motion prior.
            strength = (
                np.array([0.0, 1, 1, 1, 1, 1])[:, None]
                * np.maximum(w.sum(1), 20)[:, None]
            )
            W = strength * np.array([3.0, 3.0, 0.06, 0.035, 0.020, 0.060])
            rot = Rotation.from_matrix(
                p[:, :3, :3] @ poses[:, :3, :3].transpose(0, 2, 1)
            ).as_rotvec()
            move = p[:, :3, 3] - prior(yaw(p), self.m)
            v = np.linalg.solve(
                H + np.eye(6) * (W[:, None, :] + 0.09),
                (rhs - W * np.c_[rot, move])[:, :, None],
            )[:, :, 0]
            v /= np.maximum(
                1,
                np.maximum(
                    np.linalg.norm(v[:, :3], axis=1) / 0.07,
                    np.linalg.norm(v[:, 3:], axis=1) / 0.85,
                ),
            )[:, None]
            Q = Rotation.from_rotvec(v[:, :3]).as_matrix()
            p[:, :3, :3] = Q @ p[:, :3, :3]
            p[:, :3, 3] = (Q @ p[:, :3, 3, None])[:, :, 0] + v[:, 3:]
        return p

    def describe(self, p):
        a = float(yaw(p))
        diff = p[:3, 3] - prior(a, self.m)
        tilt = np.degrees(np.arccos(np.clip(p[2, 2], -1, 1)))
        f = [
            abs(a),
            tilt,
            *diff,
            *abs(diff),
            deviation(p, self.m),
            len(self.obj) / len(self.x),
        ]
        for obs in [self.all, self.rest if len(self.rest) > 20 else self.all, self.far]:
            b = transformed(obs, p)
            d, j = self.rt.query(b, distance_upper_bound=2.0)
            ok = np.isfinite(d)
            j = j[ok]
            res = abs(((b[ok] - self.y[j]) * self.n[j]).sum(1))
            for rad in [0.25, 0.50, 1.0, 1.8]:
                sel = d < rad
                n = len(obs)
                h = sel[ok]
                f.extend(
                    [
                        sel.mean(),
                        len(np.unique(j[h])) / n,
                        np.minimum(d / rad, 1).mean(),
                        np.sum(h * (res < 0.10)) / n,
                    ]
                )
            for angle in [0, 1, 2, 3]:
                quadrant = (
                    (b[:, 1] > 0).astype(int) + 2 * (b[:, 0] > 10).astype(int)
                ) == angle
                f.append(np.mean(quadrant & (d < 0.55)))
        return np.array(f)
