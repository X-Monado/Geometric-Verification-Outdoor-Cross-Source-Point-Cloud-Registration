import time
import torch, numpy as np
import front as f, bank71 as b
from dense72 import dense
from consensus72 import additional,byscore
from geometry71 import score,evaluate,soft_support,pairs
from choose71 import names,from_pool
def scaled(t):
    t = t.copy()
    t[:3, 3] *= 12.0
    return t


def select(x, primary, glob, use=True):
    src = x["src_points"].astype(float) / 12
    ref = x["ref_points"].astype(float) / 12
    tic = time.monotonic()
    top, extras = additional(src, ref, primary, glob)
    at = time.monotonic()
    rec = evaluate(src, ref, [primary])
    scores = score(rec["feat"], "balanced")
    win = int(scores.argmax())
    prev = rec["poses"][win]
    pool = "nc" if from_pool(rec, win)[1] else "fc"
    poses = {
        k: primary["stages"][i]
        for i, k in enumerate(["native", "feedback", "fit", "baseline"])
    }
    poses["standard"] = scaled(prev)
    choices = [(prev, rec["feat"][win], "standard")] + extras
    q = score([c[1] for c in choices], "balanced")
    candidate = int(q.argmax())

    def combined(j):
        t, feat, _ = choices[j]
        sup = 0.5 * feat[2] + 0.5 * soft_support(t, pairs(glob))
        return float(np.sqrt(feat[0] * feat[1]) * (0.35 + np.sqrt(sup)))

    old, new = combined(0), combined(candidate)
    best = candidate if new > 1.05 * old else 0
    poses["ungated"] = scaled(choices[candidate][0])
    if candidate == 0:
        assert best == 0
    # Report the full set sent to the two additional solvers, with exact duplicates removed.
    merged = np.concatenate([top, glob])
    merged = merged[np.unique(merged[:, :6], axis=0, return_index=True)[1]]

    poses["proposal"] = scaled(choices[best][0])
    poses["final"] = poses["proposal"] if use else poses["standard"]
    flags = dict(
        origin=choices[best][2] if use else "standard",
        origin71=names[rec["sources"][win]],
        oldpool=pool,
        scores=q.tolist(),
        scores_mix=[old, new],
        provisional=choices[candidate][2],
        new_ms=(at - tic) * 1000,
        prev_ms=(time.monotonic() - at) * 1000,
    )
    pools = dict(
        native=primary["nc"],
        confidence=byscore(primary["nc"], 512),
        global_nn=glob,
        baseline=primary["fc"],
        standard=primary[pool],
        graph=top,
        combined=merged,
        final=top if use else primary[pool],
    )
    return poses, pools, flags, str(primary["branch"])
