"""Geometric reranking for fine-resolution inputs. All coordinates here are in metres."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def apply(x, T):
    return x @ T[:3, :3].T + T[:3, 3]


def subset(n, k):
    return np.random.RandomState(7217).choice(n, min(k, n), replace=False)


def meter(a):
    a = np.array(a, dtype=float, copy=True)
    a[..., :3, 3] /= 12.0
    return a


def separated(ts, lim, point, scale, epsilon=0.12):
    # Approximate RMS transform distance on a sphere centered on the fragment.
    out = []
    rot = ts[:, :3, :3]
    moved = rot @ point + ts[:, :3, 3]
    f = np.column_stack([rot.reshape(-1, 9) * scale / np.sqrt(3), moved])
    good = np.ones(len(f), bool)
    for i in range(len(ts)):
        if not good[i]:
            continue
        out.append(i)
        if len(out) == lim:
            break
        d = f - f[i]
        good[np.einsum("ij,ij->i", d, d) < epsilon**2] = False
    return out


def pairs(c):
    k = np.asarray(c, float)
    return k[:, :3] / 12.0, k[:, 3:6] / 12.0, np.sqrt(np.clip(k[:, 6], 1.0e-4, 1))


def polish(T, c):
    # Local inliers around each hypothesis, robust reweighted rigid SVD.
    a, b, w = c
    if len(a) < 6:
        return T
    g = T.copy()
    for radius in (0.105, 0.066):
        r = apply(a, g) - b
        sq = np.einsum("ij,ij->i", r, r)
        mask = sq < radius**2
        if mask.sum() < 8:
            break
        x = a[mask]
        y = b[mask]
        wt = w[mask] / (1 + sq[mask] / (0.5 * radius) ** 2)
        wt /= wt.sum()
        cx = wt @ x
        cy = wt @ y
        u, s, vh = np.linalg.svd(((x - cx) * wt[:, None]).T @ (y - cy))
        if s[1] < 1.0e-5:
            break
        R = vh.T @ u.T
        if np.linalg.det(R) < 0:
            vh[-1] *= -1
            R = vh.T @ u.T
        g[:3, :3] = R
        g[:3, 3] = cy - R @ cx
    return g


def pool(bank, a):
    support, logit = bank["support"], bank["logit"]
    source = bank["bank"]
    candidates = []
    # Give precedence to geometric support and learned scores in turn.
    for val in (support, logit):
        k = min(384, len(val))
        candidates.append(np.argsort(-val, kind="stable")[:k])
    order = np.stack(candidates, axis=1).flatten()
    ts = meter(source[order])
    c = a.mean(0)
    s = np.clip(np.linalg.norm(a - c, axis=1).mean(), 0.4, 2.0)
    select = separated(ts, 14, c, s, 0.115)
    st = meter(bank["stages"])
    native = pairs(bank["nc"])
    proposals = [polish(t, native) for t in ts[select]]
    poses = np.stack([st[3], st[0], st[1], *proposals])
    return poses, native


class Cloud:
    def __init__(self, x):
        self.x = x
        self.tree = cKDTree(x)
        self.pick = subset(len(x), 1800)
        self.n = np.zeros_like(x)
        self.ready = np.zeros(len(x), bool)

    def normals(self, ix):
        ids = np.unique(ix[~self.ready[ix]])
        if len(ids):
            idx = self.tree.query(self.x[ids], k=min(14, len(self.x)))[1]
            z = self.x[idx]
            z -= z.mean(1, keepdims=True)
            _, q = np.linalg.eigh(z.transpose(0, 2, 1) @ z)
            self.n[ids] = q[:, :, 0]
            self.ready[ids] = True
        return self.n[ix]


def surface(T, src, ref, k):
    ix = src.pick[:k]
    q = apply(src.x[ix], T)
    d, j = ref.tree.query(q, distance_upper_bound=0.074)
    mask = d < 0.074
    if not mask.any():
        return 0.0
    n = ref.normals(j[mask])
    m = src.normals(ix[mask]) @ T[:3, :3].T
    cos = np.abs((n * m).sum(1))
    residual = ((q[mask] - ref.x[j[mask]]) * n).sum(1)
    w = np.exp(-0.5 * (residual / 0.019) ** 2 - 0.5 * (d[mask] / 0.046) ** 2)
    return float((w * (0.12 + 0.88 * cos**4)).sum() / len(q))


def soft_support(T, c):
    a, b, w = c
    r = apply(a, T) - b
    err = np.einsum("ij,ij->i", r, r)
    return (np.maximum(0.0, 1.0 - err / 0.085**2) ** 2 @ w) / max(1.0e-8, w.sum())


def features(T, s, r, corr, k=1600):
    a = surface(T, s, r, k)
    b = surface(np.linalg.inv(T), r, s, k)
    f = sum(soft_support(T, c) for c in corr) / len(corr)
    return np.array([a, b, f])


def score(feature, mode):
    a, b, c = np.asarray(feature).T
    cov = np.sqrt(a * b)
    if mode == "surface":
        return cov
    if mode == "balanced":
        return cov * (0.35 + np.sqrt(c))
    if mode == "match":
        return cov * (0.10 + np.sqrt(c))
    raise KeyError(mode)


def refine(T, s, r):
    g = T.copy()
    ix = s.pick[:1200]
    p = s.x[ix]
    n = s.normals(ix)
    for radius in (0.105, 0.088, 0.075, 0.062, 0.052, 0.045):
        a = apply(p, g)
        d, j = r.tree.query(a, distance_upper_bound=radius)
        good = d < radius
        if good.sum() < 35:
            break
        a = a[good]
        m = r.normals(j[good])
        cs = np.abs(((n[good] @ g[:3, :3].T) * m).sum(1))
        e = ((a - r.x[j[good]]) * m).sum(1)
        w = (
            (1 - (d[good] / radius) ** 2) ** 2
            * cs**2
            / (1 + (e / (0.35 * radius)) ** 2)
        )
        if w.sum() < 10:
            break
        center = a.mean(0)
        A = np.column_stack((np.cross(a - center, m), m))
        lhs = A.T * w
        dx = np.linalg.solve(lhs @ A + np.eye(6) * (0.0003 * w.sum()), -lhs @ e)
        if np.linalg.norm(dx) > 0.15:
            break
        R = Rotation.from_rotvec(dx[:3]).as_matrix()
        g[:3, :3] = R @ g[:3, :3]
        g[:3, 3] = R @ (g[:3, 3] - center) + center + dx[3:]
        if np.linalg.norm(dx) < 0.0001:
            break
    return g


def candidates(s, r, bank):
    ts, native = pool(bank, s.x)
    # Shortlist bootstrap hypotheses with sparse probes, always retaining raw and final estimates.
    coarse = np.array([features(t, s, r, [native], 360) for t in ts])
    rank = score(coarse, "balanced")
    order = np.r_[0, 1, 2, np.argsort(-rank[3:]) + 3].astype(int)
    ix = separated(ts[order], 6, s.x.mean(0), 0.75, 0.08)
    chosen = order[ix]
    poses = list(ts[:3])
    source = [0, 1, 2]
    for i in chosen:
        q = refine(ts[i], s, r)
        poses.append(q)
        source.append(3 if i == 0 else 4 if i == 1 else 5 if i == 2 else 6)
    return np.stack(poses), np.array(source), native


def evaluate(src, ref, banks):
    s = Cloud(np.asarray(src, float))
    r = Cloud(np.asarray(ref, float))
    cases = [candidates(s, r, z) for z in banks]
    poses = np.concatenate([w[0] for w in cases])
    sources = np.concatenate([w[1] for w in cases])
    view = np.concatenate([np.full(len(w[0]), k) for k, w in enumerate(cases)])
    feat = np.stack(
        [features(t, s, r, [cases[0][2]]) for t in poses[: len(cases[0][0])]]
    )
    combined = feat
    if len(cases) == 2:
        t = [features(x, s, r, [cases[0][2]]) for x in cases[1][0]]
        combined = np.vstack([feat, t])
        combined[:, 2] = 0.5 * (
            combined[:, 2] + np.array([soft_support(x, cases[1][2]) for x in poses])
        )
    return dict(poses=poses, sources=sources, view=view, feat=feat, combined=combined)
