"""GPU compatibility graph plus a bounded, CPU-based surface check. Distances are metric."""

import torch
import numpy as np
import geometry71 as g
import consensus72 as co


def merge(left, right, n=256):
    if not n:
        return left[:512]
    # Take n high ranking new edges then fill the budget with distinct old edges.
    q = np.vstack((right[:n], left, right[n:]))
    keys = (
        np.ascontiguousarray(q[:, :6])
        .view(np.dtype((np.void, 6 * q.dtype.itemsize)))
        .reshape(-1)
    )
    k = np.sort(np.unique(keys, return_index=True)[1])[:512]
    return q[k]


def support(t, raw, glob, dot):
    return np.array([g.soft_support(t, g.pairs(c)) for c in (raw, glob, dot)])


def quality(sup):
    return float(np.min(sup / np.array([0.04, 0.075, 0.09])))


def adjust(t, s, r):
    # Final symmetric point-plane correction. Small steps only, in metres.
    from scipy.spatial.transform import Rotation

    z = t.copy()
    ix = s.pick[:1550]
    jx = r.pick[:1550]
    for radius in (0.046, 0.033, 0.025):
        a = g.apply(s.x[ix], z)
        b = r.x[jx]
        d1, j = r.tree.query(a, distance_upper_bound=radius)
        d2, i = s.tree.query((b - z[:3, 3]) @ z[:3, :3], distance_upper_bound=radius)
        f = d1 < radius
        h = d2 < radius
        if min(f.sum(), h.sum()) < 45:
            break
        left = np.r_[ix[f], i[h]]
        right = np.r_[j[f], jx[h]]
        a = g.apply(s.x[left], z)
        b = r.x[right]
        n = s.normals(left) @ z[:3, :3].T
        m = r.normals(right)
        c = (n * m).sum(1)
        axis = 0.5 * (m + np.sign(c[:, None]) * n)
        d = np.r_[d1[f], d2[h]]
        e = ((a - b) * axis).sum(1)
        weight = (1 - (d / radius) ** 2) ** 2 * c**4 / (1 + (e / (radius * 0.32)) ** 2)
        if weight.sum() < 20:
            break
        center = a.mean(0)
        J = np.column_stack([np.cross(a - center, axis), axis])
        L = J.T * weight
        dx = np.linalg.solve(L @ J + np.eye(6) * (0.0004 * weight.sum()), -L @ e)
        if np.linalg.norm(dx) > 0.027:
            break
        R = Rotation.from_rotvec(dx[:3]).as_matrix()
        z[:3, :3] = R @ z[:3, :3]
        z[:3, 3] = R @ (z[:3, 3] - center) + center + dx[3:]
        if np.linalg.norm(dx) < 0.0002:
            break
    return z


@torch.no_grad()
def rank_dot(s, r, c, seed=True):
    a, b, w = g.pairs(c)
    if len(c) < 6:
        return c, np.empty((0, 4, 4))

    def tensor(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float32)

    M = co.affinity(
        tensor(a), tensor(b), tensor(co.normals(s, a)), tensor(co.normals(r, b))
    )
    # Weighted votes from nearby saliency levels, limiting domination by the densest clique.
    W = tensor(w)
    v = W
    for _ in range(2):
        u = M @ v
        v = W * (0.06 + u / (u.mean() + 1e-6))
    idx = torch.argsort(v, descending=True, stable=True).cpu().numpy()
    if seed:
        p = co.seed_fit(a, b, M, W)
    else:
        p = np.empty((0, 4, 4))
    return c[idx], p


def improve(s, r, c, ts, raw, glob, t):
    # Compare each alternative against the incumbent; score both on identical evidence.
    if len(ts) == 0:
        return [(t, np.zeros(6))]
    v = co.support(ts, c, "cuda")
    order = np.argsort(-v, kind="stable")
    ids = g.separated(ts[order], 8, s.x.mean(0), 0.75, 0.115)
    src = [g.pairs(a) for a in (raw, glob, c)]

    def signals(z, n):
        f = g.features(z, s, r, src[:1], n)
        return np.r_[f, [g.soft_support(z, j) for j in src[1:]], np.sqrt(f[0] * f[1])]

    alts = [g.polish(ts[order[j]], src[2]) for j in ids]
    pre = np.stack([signals(z, 320) for z in alts])
    ix = np.argsort(-pre[:, 5] * (0.30 + np.sqrt(pre[:, 4])))[:2]
    out = [(t, signals(t, 1600))]
    for k in ix:
        q = g.refine(alts[k], s, r)
        out.append((q, signals(q, 1600)))
    return out


def choose(alts, rule):
    if rule == "off" or len(alts) == 1:
        return 0
    f = np.stack([v[1] for v in alts])
    v = f[:, 5] * (0.35 + np.sqrt(f[:, 2:5].mean(1)))
    k = int(v.argmax())
    if rule == "soft":
        return k if v[k] > 1.03 * v[0] else 0
    if rule == "strict":
        return k if v[k] > 1.10 * v[0] and f[k, 4] > f[0, 4] else 0
    if rule == "mixed":
        return (
            k
            if v[k] > 1.03 * v[0] and f[k, 4] > 0.01 and f[k, 4] > 1.5 * f[0, 4]
            else 0
        )
    raise ValueError(rule)
