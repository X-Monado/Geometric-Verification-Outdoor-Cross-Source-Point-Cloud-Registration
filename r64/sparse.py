import numpy as np
import torch

from outdoor_registration.data import voxelize

from . import matching as fast
from . import refinement
from .evidence import Evidence
from .floor_search import constrained
from .floor_search import evidence as shape
from .forest import predict
from .ground_shape import flat
from .initial import register as bare
from .plausibility import bad
from .pose_score import score
from .sampling import sample
from .scale_selection import decide, quality
from .support import STEMS, Support
from .yaw_search import search


@torch.no_grad()
def register(x, net, config, raw=None, workers=4, prepared=None, background=None):
    (cfg, (head, rule)), (learned, threshold, guard, plane) = config
    if not refinement.tiny(len(x["src_points"]), len(x["ref_points"])):
        return fast.register(
            x, net, cfg, workers=workers, prepared=prepared, background=background
        )
    if raw is None:
        raise ValueError("Sparse input requires both raw XYZ clouds")
    first = fast.register(x, net, cfg, workers=workers, prepared=prepared)
    p0 = np.array(first["source_to_reference"])
    a, b = [voxelize(v, 0.15) for v in raw]
    i = int(x["metadata_index"])
    geo = Support(a, b)
    if len(b) > 30000:
        rng = np.random.RandomState(7351 + i + 100000)
        b = b[np.sort(rng.choice(len(b), 30000, replace=False))]
    p1 = np.array(bare(sample(a * 2.0, b * 2.0, i), net, None)["safe"])
    p1[:3, 3] *= 0.5
    observations = np.stack([geo.describe(v) for v in (p0, p1)])
    sc = observations[:, :6]
    prev = int(decide(sc[None], quality(sc, head)[None], rule)[0])
    poses = {0: p0, 1: p1}
    win = 5 if prev else 0
    if prev:
        poses[5] = geo.fit(p1)
    evidence = Evidence(geo)
    incumbent = evidence.one(poses[win])
    base_score = float(score(predict(incumbent[None], learned))[0])
    ordinary, relaxed, tol, _ = guard
    outside = tol is not None and bool(bad(incumbent, tol))
    retry = outside or base_score < threshold
    grounded = bool(
        retry
        and plane is not None
        and (outside or not plane[2])
        and flat(shape(evidence), plane)
    )
    if retry:
        new = constrained(evidence) if grounded else search(geo)
        if new:
            q = score(predict(np.stack([evidence.one(p) for p in new]), learned))
            j = int(q.argmax())
            if q[j] > base_score + (relaxed if outside else ordinary):
                return dict(
                    source_to_reference=new[j].tolist(),
                    fan=first["fan"],
                    sparse=("floor" if grounded else "yaw") + str(j + 1),
                    passes=2,
                    search=True,
                    constrained=grounded,
                )

    return dict(
        source_to_reference=poses[win].tolist(),
        fan=first["fan"],
        sparse=STEMS[win],
        passes=2,
        search=retry,
        constrained=grounded,
    )
