import numpy as np
from scipy.spatial import cKDTree

from .geometry import transformed
from .point_to_plane import anchored_fit
from .scale_selection import features as compact
from .surfaces import _Normals

LABELS = ["shift", "zoom", "local_native", "local_feedback", "local_safe"]

STEMS = LABELS + ["zoom_fit", "local_fit"]


class Support:
    def __init__(self, x, y):
        self.x, self.y = x.astype(float), y.astype(float)
        self.st, self.rt = cKDTree(self.x), cKDTree(self.y)
        self.normals = _Normals(self.rt, self.y)
        self.center = np.median(self.x, axis=0)
        self.d = np.linalg.norm(self.x - self.center, axis=1)
        self.rad = max(np.quantile(self.d, 0.85), 0.2)
        self.size = [
            np.log(len(x)),
            np.log(len(y)),
            self.rad,
            np.median(self.d),
            np.mean(self.d > 2 * self.rad),
        ]

    def fit(self, p):
        return anchored_fit(
            self.rt,
            self.y,
            self.normals,
            self.normals.confidence,
            self.x,
            p,
            0.36,
            0.035,
            6,
        )

    def describe(self, p):
        x, y = self.x, self.y
        a = transformed(x, p)
        f, j = self.rt.query(a, distance_upper_bound=0.61)
        b, i = self.st.query((y - p[:3, 3]) @ p[:3, :3], distance_upper_bound=0.61)
        row = []
        for d in (0.15, 0.30, 0.60):
            keep = f < d
            mutual = (i[j[keep]] == np.flatnonzero(keep)).sum()
            row.extend([keep.mean(), (b < d).mean(), mutual / len(x)])
        aux = []
        for d in (0.08, 0.16, 0.3):
            keep = f < d
            k = int(keep.sum())
            aux += [
                k / len(x),
                len(np.unique(j[keep])) / len(x),
                np.minimum(f, d).mean() / d,
                np.mean(keep & (self.d > self.rad)),
            ]
            if k >= 6:
                l = np.sqrt(np.maximum(0, np.linalg.eigvalsh(np.cov(a[keep].T))))
                aux.extend(np.clip(l / self.rad, 0, 3))
            else:
                aux.extend([0.0] * 3)
        c = transformed(self.center[None], p)[0]
        aux += [
            np.log1p(np.linalg.norm(c)),
            np.log1p(np.linalg.norm(c) / self.rad),
            np.mean(np.linalg.norm(a, axis=1) < 8),
        ]
        return np.r_[row, compact(np.array([row[:6]]))[0, 6:], aux, self.size]
