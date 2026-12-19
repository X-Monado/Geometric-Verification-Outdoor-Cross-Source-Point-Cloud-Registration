import numpy as np

from .yaw_search import ground_basis


class Evidence:
    def __init__(self, s):
        self.s = s
        self.basis, self.n = ground_basis(s.x)
        self.r = np.linalg.norm(s.x - np.median(s.x, axis=0), axis=1)
        self.spread = np.quantile(self.r, 0.90)
        a = s.y
        f = a[(a[:, 0] > 1) & (a[:, 0] < 6) & (np.abs(a[:, 1]) < 2.5)]
        self.floor = np.quantile((f if len(f) > 40 else a)[:, 2], 0.20)

    def one(self, p):
        x, y = self.s.x, self.s.y
        a = x @ p[:3, :3].T + p[:3, 3]
        aux = []
        d, j = self.s.rt.query(a)
        n = self.s.normals[j]
        conf = self.s.normals.confidence[j]
        alignment = np.abs((n * (self.n @ p[:3, :3].T)).sum(1))
        perp = np.abs(((a - y[j]) * n).sum(1))
        weights = 1 / np.maximum(1, np.bincount(j)[j]) ** 0.5
        tight = 1 / (1 + (perp / 0.05) ** 2)
        support = alignment**2 * conf * tight * weights
        for radius in [0.10, 0.18, 0.35, 0.65]:
            w = np.maximum(0, 1 - (d / radius) ** 2) ** 2
            m = w.sum() + 1.0e-6
            aux.extend(
                [
                    w.mean(),
                    (w * weights).mean(),
                    (w * support).mean(),
                    w @ tight / m,
                    w @ alignment / m,
                    (w * support * (self.r > 0.7 * self.spread)).mean(),
                ]
            )
        for v in [d, perp]:
            aux.extend(np.quantile(v, [0.1, 0.25, 0.5, 0.75, 0.9]))
        c = np.median(a, axis=0)
        low, high = np.quantile(a, [0.10, 0.90], axis=0)
        v = a[:, 0]
        dz = a[:, 2] - self.floor
        az = np.arctan2(a[:, 1], v)
        aux.extend(
            [
                abs(c[1]),
                c[0],
                abs(c[0] - (1.4 + 0.75 * self.spread)),
                abs(c[2] - self.floor),
                np.abs(np.median(az)),
                abs(np.quantile(dz, 0.2)),
                abs(np.quantile(dz, 0.05)),
                np.mean(dz < -0.14),
                np.mean(dz > 0.22),
                np.mean(v > 0),
                np.mean(np.abs(az) < 0.89),
                np.mean(np.abs(az) < 0.6),
                np.mean(d < 0.3),
                np.mean((d < 0.3) & (dz > 0.22)),
                np.mean((d < 0.3) & (dz < 0.16)),
                np.mean((d < 0.3) & (v > 1.5)),
                np.abs(self.basis[2] @ p[2, :3]),
            ]
        )
        aux.extend(np.r_[low, high, high - low])
        # Information along the weakest constrained directions.
        w = support * np.maximum(0, 1 - (d / 0.35) ** 2) ** 2
        J = np.column_stack((np.cross((a - c) / max(self.spread, 0.1), n), n))
        ev = np.linalg.eigvalsh((J.T * w) @ J / max(len(x), 1))
        aux.extend(ev)
        ncols = 8
        bins = np.floor((az + 1) * ncols / 2).clip(0, ncols - 1).astype(int)
        counts = np.bincount(bins, weights=w, minlength=ncols)
        aux.extend(
            [
                counts.min() / len(a),
                counts.max() / len(a),
                np.sqrt(counts / len(a)).sum(),
                np.mean(counts > 1),
            ]
        )
        return np.array(aux)
