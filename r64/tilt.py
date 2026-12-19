import numpy as np
from scipy.spatial.transform import Rotation


def rotate(pose, frame, use, y, mode, scale):
    v = y.copy()
    if mode == "tilt":
        v[:, 2] = 0
    elif mode == "heading":
        v[:, :2] = 0
    a = pose.copy()
    delta = Rotation.from_rotvec(
        np.einsum("nij,nj->ni", frame[use], v[use]) * scale, degrees=True
    ).as_matrix()
    a[use, :3, :3] = delta @ pose[use, :3, :3]
    return a
