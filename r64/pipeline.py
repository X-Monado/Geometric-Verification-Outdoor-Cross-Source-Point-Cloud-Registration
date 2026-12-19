import numpy as np
import torch

from . import refinement, sparse
from .coverage import check
from .motion import LABELS, Cloud, deviation, eligible
from .ranking import decisions, scores


def recover(x, result, cfg):
    a, b = x["src_points"], x["ref_points"]
    out = dict(result, motion_retry=False, motion_choice="base")
    if cfg is None or not eligible(a, b):
        return out
    u, forest, rule, checked = cfg
    p = np.asarray(result["source_to_reference"], float)
    d = float(deviation(p, u))
    out["motion_dev"] = d
    if d <= rule["gate"]:
        return out
    cloud = Cloud(np.asarray(a, float), np.asarray(b, float), u)
    bank = cloud.candidates(p)
    X = np.stack([cloud.describe(v) for v in bank])
    q = scores(X[None], forest)
    k = int(decisions(q, np.array([d]), rule)[0])
    validated, gain = check(X[None], np.array([k]))
    out.update(geometry_gain=float(gain[0]), motion_proposal=LABELS[k])
    if checked:
        k = int(validated[0])
    out.update(
        source_to_reference=bank[k].tolist(),
        motion_retry=True,
        motion_choice=LABELS[k],
        motion_scores=q[0].tolist(),
    )
    return out


@torch.no_grad()
def register(x, net, config, raw=None, workers=4, prepared=None):
    result = sparse.register(x, net, config[0], raw, workers, prepared)
    return recover(x, result, config[1])


def stream(ds, indices, net, config, workers=4):
    """Yield in input order. Precompute one graph and keep at most one outstanding CPU fit."""
    from concurrent.futures import ThreadPoolExecutor

    def prepare(i):
        if hasattr(ds, "cache"):
            ds.cache.clear()
        x = dict(ds[i])
        x.pop("transform", None)
        obs = {k: x[k] for k in ("src_points", "ref_points", "src_feats", "ref_feats")}
        b = refinement.graph_batch(obs, net[1], net[2], threads=workers)
        return x, b, refinement.raw_for(ds, i, x)

    def collect(job):
        x, b, res = job
        value = res if isinstance(res, dict) else res.result()
        if value is None:
            value = sparse.register(x, net, config[0], workers=workers, prepared=b)
        return x["pair_id"], recover(x, value, config[1])

    ids = iter(indices)
    first = next(ids, None)
    if first is None:
        return
    with ThreadPoolExecutor(1) as inputs, ThreadPoolExecutor(1) as outputs:
        loaded = inputs.submit(prepare, first)
        pending = None
        while loaded is not None:
            x, b, raw = loaded.result()
            i = next(ids, None)
            loaded = inputs.submit(prepare, i) if i is not None else None
            res = sparse.register(
                x,
                net,
                config[0],
                raw,
                workers=workers,
                prepared=b,
                background=outputs if raw is None else None,
            )
            if pending is not None:
                yield collect(pending)
            pending = (x, b, res)
        yield collect(pending)
