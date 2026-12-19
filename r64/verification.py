import numpy as np
from scipy.spatial import cKDTree

from .geometry import transformed


def verify_switch(src, ref, old, new):
    tree_ref, tree_src = cKDTree(ref), cKDTree(src)

    def support(pose):
        u = tree_ref.query(transformed(src, pose), distance_upper_bound=0.3)[0]
        q = (ref - pose[:3, 3]) @ np.linalg.inv(pose[:3, :3]).T
        v = tree_src.query(q, distance_upper_bound=0.3)[0]
        return np.array([np.mean(u < 0.3), np.mean(v < 0.3)])

    a, b = support(old), support(new)
    accept = bool(np.all(b >= a) and np.any(b > a))
    return accept, dict(
        original_forward=a[0], original_reverse=a[1], new_forward=b[0], new_reverse=b[1]
    )
