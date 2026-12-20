from deploy73 import p,g,a,co,f,original,retrieve
from unittest.mock import patch
import torch, numpy as np
def predict(x, batch, model, extra=False):
    net, cfg = model
    s, r = [g.Cloud(x[k + "_points"].astype(float) / 12.0) for k in ("src", "ref")]
    raw = net[0](f.cuda(batch))
    native = f.corr(raw)
    glob = p.dense(raw)
    dot = retrieve(raw, "dot")
    # Form reported pools before examining any pose. Keep the original seeds for reuse.
    bank = co.rank_matches(s, r, native, glob)
    old = bank[0]
    pools = dict(native=native, cosine=glob, dot=dot[:512], final=old)
    if extra:
        new, ts = a.rank_dot(s, r, dot)
        pools.update(ranked=new[:512], supplement=a.merge(old, new, 128))
    init = f.pose(raw)
    t = g.meter(init)
    conf = a.quality(a.support(t, native, glob, dot))
    if conf >= cfg["threshold"]:
        z = g.refine(t, s, r)
        conf = min(conf, a.quality(a.support(z, native, glob, dot)))
    ready = conf >= cfg["threshold"]
    flags = dict(
        fast=bool(ready), quality=conf, expanded=False, switched=False, origin="native"
    )
    if ready:
        pose = p.scaled(z)
        branch = "fast"
    else:

        def reuse(src, ref, nc, gl, *args):
            assert src is s and ref is r and np.array_equal(nc, native) and gl is glob
            return bank

        with patch.object(co, "rank_matches", reuse):
            poses, _, info, branch = original(x, net, raw, glob, s, r)
        pose = poses["final"]
        flags.update(origin=info["origin"])
    poses = dict(native=init, final=pose)
    if extra:
        poses["supplement"] = pose
        if not ready:
            est = g.meter(pose)
            if (
                g.soft_support(est, g.pairs(dot)) < 0.035
                and g.soft_support(est, g.pairs(glob)) < 0.06
            ):
                flags.update(expanded=True)
                proposals = a.improve(s, r, dot, ts, native, glob, est)
                win = a.choose(proposals, "strict")
                if win:
                    poses["supplement"] = p.scaled(proposals[win][0])
                    flags.update(switched=True)
    return poses, pools, flags, branch
