import numpy as np
from scipy.spatial import cKDTree

from .point_to_plane import anchored_fit


class _Normals:
    """Serves normals[indices] and fills the corresponding confidence entries.

    The locked solver reads normals[j] before confidence[j] on each iteration.
    Use the full reference KD tree for every 12-NN search, including previously
    unmatched points. Only the set of query points changes.
    """

    def __init__(self, tree, ref):
        self.tree, self.ref = tree, ref
        self.normals = np.empty_like(ref)
        self.confidence = np.full(len(ref), np.nan)

    def __getitem__(self, j):
        ids = np.unique(j[np.isnan(self.confidence[j])])
        if len(ids):
            dist, knn = self.tree.query(self.ref[ids], k=12)
            patch = self.ref[knn]
            patch -= patch.mean(axis=1, keepdims=True)
            values, vectors = np.linalg.eigh(patch.transpose(0, 2, 1) @ patch)
            flatness = (values[:, 1] - values[:, 0]) / np.maximum(values[:, 1], 1e-8)
            self.confidence[ids] = np.clip(flatness, 0, 1) ** 2 / (
                1 + (dist[:, -1] / 1.5) ** 2
            )
            self.normals[ids] = vectors[:, :, 0]
        return self.normals[j]


def surface_fit(ref, src, feedback, stages=((0.6, 0.05, 5),)):
    ref, src, pose = (np.asarray(a, dtype=np.float64) for a in (ref, src, feedback))
    if len(ref) < 12 or len(src) < 40:
        return pose.copy()
    tree = cKDTree(ref)
    normals = _Normals(tree, ref)
    for radius, penalty, iterations in stages:
        pose = anchored_fit(
            tree,
            ref,
            normals,
            normals.confidence,
            src,
            pose,
            radius,
            penalty,
            iterations,
        )
    return pose
