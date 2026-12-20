import torch, numpy as np
import front as f, back as b, policy
from engine import decision
from r64 import pipeline
cfg67=decision()
def propose(x, net, v, teacher, override=None):
    m, _, _, h = net
    i = x["metadata_index"]
    if teacher:
        import teacher68

        raw = teacher68.forward(m, f.cuda(v))
    else:
        raw = m(f.cuda(v))
    y, _, support, score = f.predict(m, h, raw, i)
    bank = f.gen(raw, i)
    tag = override
    if tag is None:
        state = policy.rank(
            dict(
                score=f.npcpu(score),
                support=f.npcpu(support),
                bank=f.npcpu(bank[:, :3]),
            ),
            x["src_points"].astype(float),
        )
        tag = policy.choose(state, cfg67["rank"])
    if tag == "count" and int(support.argmax()) != int(score.argmax()):
        y = f.from_prior(m, h, raw, bank[support.argmax()])
    z = {
        "xyz": f.xyz_digest(x),
        "native": f.pose(raw),
        tag: f.pose(y),
        tag + "_corr": f.corr(y),
        "native_corr": f.corr(raw),
    }
    solver = b.Solve(x, z, "", net)
    solver.network = (raw, None)
    return tag, solver, z
