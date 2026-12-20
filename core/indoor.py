import torch, numpy as np
import teacher68, cascade73 as prev
from cascade73 import g, co, a, f, p
from deploy73 import ReuseFirst
from graph4 import graph_batch
def inputs(ref, src, index, net, cap=30000):
    obs = {}
    for k, y in [("ref", ref), ("src", src)]:
        v = np.asarray(y, dtype=np.float32)
        if v.ndim != 2 or v.shape[1] != 3 or len(v) < 14 or not np.isfinite(v).all():
            raise ValueError("Expected finite voxelized XYZ in metres")
        if cap and len(v) > cap:
            rng = np.random.RandomState(7351 + index + (100000 if k == "src" else 0))
            v = v[np.sort(rng.choice(len(v), cap, replace=False))]
        obs[k + "_points"] = np.ascontiguousarray(v)
        obs[k + "_feats"] = np.ones((len(v), 1), np.float32)
    batch = graph_batch(obs, net[1], net[2], threads=2)
    x = {k: v * 12 if "points" in k else v for k, v in obs.items()}
    x["metadata_index"] = int(index)
    return x, batch


def compact(c):
    # No predicted pose used in ranking. Only distinct points vote for rigid edges.
    v = co.byscore(c, 1536)
    if len(v) < 8:
        return v, np.empty((0, 4, 4))
    x, y, w = g.pairs(v)
    xx, yy = [torch.as_tensor(z, device="cuda", dtype=torch.float32) for z in (x, y)]
    l, r = torch.cdist(xx, xx), torch.cdist(yy, yy)
    m = (1 - ((l - r) / 0.055).square()).clamp_min_(0) * ((l > 0.13) & (r > 0.13))
    base = torch.as_tensor(w, device="cuda", dtype=torch.float32).sqrt()
    z = base
    for _ in range(2):
        t = m @ z
        z = base * (0.05 + t / (t.mean() + 1e-8))
    ids = torch.argsort(z, descending=True, stable=True)[:512]
    return v[ids.cpu().numpy()], (x, y, m, base)


def blend(t, q, alpha):
    from scipy.spatial.transform import Rotation

    a = t.copy()
    d = Rotation.from_matrix(q[:3, :3] @ t[:3, :3].T).as_rotvec()
    a[:3, :3] = Rotation.from_rotvec(alpha * d).as_matrix() @ t[:3, :3]
    a[:3, 3] += alpha * (q[:3, 3] - t[:3, 3])
    return a


def fast_refine(t, s, r, nc):
    q = g.refine(t, s, r)
    c = g.pairs(nc)
    before = g.soft_support(t, c)
    after = g.soft_support(q, c)
    # Limit drift on an already supported estimate. Large moves need independent verification.
    d = g.apply(s.x[s.pick], q) - g.apply(s.x[s.pick], t)
    shift = float(np.sqrt((d * d).sum(1).mean()))
    reliable = bool(
        before >= 0.18 and after >= 0.16 and after >= 0.82 * before and shift < 0.065
    )
    return (
        q,
        blend(t, q, 0.55),
        reliable,
        dict(before=float(before), after=float(after), shift=shift),
    )


def weak(s, r, raw, ranked, data, z, refined):
    poses, pools, flags, _ = z
    old = g.meter(poses["supplement"])
    c = [g.pairs(k) for k in (raw, ranked, pools["cosine"], pools["dot"])]

    def signal(t, count):
        f = g.features(t, s, r, c, count)
        return np.sqrt(f[0] * f[1]) * (0.35 + np.sqrt(f[2]))

    opts = [old, refined]
    if len(data) == 4:
        x, y, m, w = data
        ts = co.seed_fit(x, y, m, w)
        votes = co.support(ts, raw, "cuda")
        order = np.argsort(-votes, kind="stable")
        if len(ts):
            keep = g.separated(ts[order], 6, s.x.mean(0), 0.75, 0.095)
            candidates = [g.polish(ts[order[j]], c[0]) for j in keep]
            for j in np.argsort([-signal(t, 360) for t in candidates])[:2]:
                opts.append(g.refine(candidates[j], s, r))
    scores = [signal(t, 1500) for t in opts]
    j = int(np.argmax(scores))
    take = j if scores[j] > 1.08 * scores[0] else 0
    return opts[take], take


def opt(x, net, raw, existing=None):
    s, r = [g.Cloud(x[k + "_points"].astype(float) / 12) for k in ("src", "ref")]
    t = g.meter(f.pose(raw))
    nc = f.corr(raw)
    ranked, data = compact(nc)
    q, small, ready, flags = fast_refine(t, s, r, nc)
    flags.update(quick=ready, replace=0)
    if ready:
        out = small
    else:
        z = existing if existing is not None else cascade(x, net, raw)
        out, flags["replace"] = weak(s, r, nc, ranked, data, z, q)
    return p.scaled(out), ranked, flags, p.scaled(q), p.scaled(small)


def cascade(x,net,raw):
    model=(ReuseFirst(net[0],raw),*net[1:])
    return prev.predict(x,{},(model,dict(threshold=1.0)),extra=True)
