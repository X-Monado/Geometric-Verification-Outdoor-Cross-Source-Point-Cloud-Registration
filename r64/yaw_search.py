import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .point_to_plane import anchored_fit
from .surfaces import _Normals


def ground_basis(x):
    nn = _Normals(cKDTree(x), x)
    n = nn[np.arange(len(x))]
    weight = nn.confidence
    u = np.linalg.eigh((n.T * weight) @ n)[1][:, -1]
    for _ in range(4):
        weight2 = weight / (1 + ((1 - (n @ u) ** 2) / 0.04) ** 2)
        u = np.linalg.eigh((n.T * weight2) @ n)[1][:, -1]
    d = x - np.median(x, axis=0)
    d = d[np.linalg.norm(d, axis=1) <= np.quantile(np.linalg.norm(d, axis=1), 0.94)]
    d = d - (d @ u)[:, None] * u
    a = np.linalg.eigh(d.T @ d)[1][:, -1]
    return np.stack([a, np.cross(u, a), u]), n


def seeds(x, y, basis, count=24):
    # Tilt, then sweep the full azimuth. Consider both signs of the dominant plane.
    angle = np.arange(count) * 360.0 / count
    angles = Rotation.from_euler("z", angle, degrees=True).as_matrix()
    R = np.concatenate([angles @ basis, angles @ np.diag([1.0, -1.0, -1.0]) @ basis])
    centered = x - np.median(x, axis=0)
    spread = np.quantile(np.linalg.norm(centered, axis=1), 0.90)
    distance = np.clip(1.4 + 0.75 * spread, 1.8, 6.0)
    A = x @ R.transpose(0, 2, 1)
    t = -np.median(A, axis=1)
    t[:, 0] += distance
    floor = y[(y[:, 0] > 1) & (y[:, 0] < 6) & (np.abs(y[:, 1]) < 2.5)]
    h = np.quantile((floor if len(floor) >= 40 else y)[:, 2], 0.2)
    t[:, 2] = h - np.quantile(A[:, :, 2], 0.2, axis=1)
    return R, t


def search(s):
    x = s.x
    ref = s.y
    zone = (
        (ref[:, 0] > -0.5)
        & (ref[:, 0] < 13)
        & (np.abs(ref[:, 1]) < 7)
        & (np.abs(ref[:, 2]) < 3)
    )
    y = ref[zone]
    if len(y) < 60 or len(x) < 40:
        return []
    tree = cKDTree(y)
    normal = _Normals(tree, y)
    nv = normal[np.arange(len(y))]
    basis, nx = ground_basis(x)
    R, t = seeds(x, y, basis)
    center = np.median(x, axis=0)
    ids = np.argsort(np.linalg.norm(x - center, axis=1), kind="stable")
    ids = ids[np.linspace(0, int(0.98 * (len(x) - 1)), min(160, len(x)), dtype=int)]
    xx = x[ids] - center
    c = R @ center + t
    # Point-to-plane alignment with a weak point-to-point term for tangential motion.
    for step in range(15):
        rad = 0.9 if step < 5 else 0.58 if step < 10 else 0.35
        p = xx @ R.transpose(0, 2, 1)
        a = p + c[:, None, :]
        d, j = tree.query(a, distance_upper_bound=rad)
        j = np.minimum(j, len(y) - 1)
        n = nv[j]
        diff = a - y[j]
        res = (n * diff).sum(2)
        compat = (n * (nx[ids] @ R.transpose(0, 2, 1))).sum(2) ** 2
        w = (
            ((1 - (np.minimum(d, rad) / rad) ** 2) ** 2)
            * (0.2 + 0.8 * normal.confidence[j])
            * (0.25 + 0.75 * compat)
        )
        w /= 1 + (res / (rad * 0.32)) ** 2
        J = np.concatenate([np.cross(p, n), n], axis=2)
        JT = (J * w[:, :, None]).transpose(0, 2, 1)
        H = JT @ J
        b = -(JT @ res[:, :, None])[:, :, 0]
        gamma = 0.055
        w *= gamma
        eye = np.eye(3)
        q = (p * w[:, :, None]).sum(1)
        mat = np.cross(q[:, None], eye[None])
        H[:, :3, 3:] -= mat
        H[:, 3:, :3] += mat
        H[:, 3:, 3:] += w.sum(1)[:, None, None] * eye
        V = (p * w[:, :, None]).transpose(0, 2, 1) @ p
        H[:, :3, :3] += V.trace(axis1=1, axis2=2)[:, None, None] * eye - V
        b[:, :3] -= (np.cross(p, diff) * w[:, :, None]).sum(1)
        b[:, 3:] -= (diff * w[:, :, None]).sum(1)
        step6 = np.linalg.solve(H + np.eye(6) * 0.07, b[:, :, None])[:, :, 0]
        R = Rotation.from_rotvec(step6[:, :3]).as_matrix() @ R
        c += step6[:, 3:]
        if step in (4, 9, 14):
            scores = (
                np.exp(-np.minimum(d, rad) ** 2 / (0.36 * rad**2))
                * (0.25 + 0.75 * compat)
            ).mean(1)
            take = []
            for i in np.argsort(-scores):
                if all(
                    (R[i] * R[jj]).sum() < 2.98 or np.linalg.norm(c[i] - c[jj]) > 0.25
                    for jj in take
                ):
                    take.append(i)
                if len(take) >= {4: 16, 9: 7, 14: 3}[step]:
                    break
            R = R[take]
            c = c[take]
    candidates = []
    for r, v in zip(R, c):
        p = np.eye(4)
        p[:3, :3] = r
        p[:3, 3] = v - r @ center
        p = anchored_fit(
            s.rt, ref, s.normals, s.normals.confidence, x, p, 0.50, 0.004, 10
        )
        candidates.append(s.fit(p))
    return candidates
