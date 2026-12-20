import torch, numpy as np
from unittest.mock import patch
import front as f
import eval68 as v
def forward(x, y, batch, net, mode):
    i = int(y["metadata_index"])
    cap = {}
    original = f.predict

    def inspect(*a):
        z = original(*a)
        cap["support"] = f.npcpu(z[-2])
        cap["logit"] = f.npcpu(z[-1])
        return z

    with patch.object(f, "predict", inspect):
        tag, sol, z = v.propose(y, net, batch, False)
    raw = sol.network[0]
    bank = f.npcpu(f.gen(raw, i))
    out, flags, fit, _ = sol.run(tag, penalty=0.0)
    flags.update(sparse="off", search=False)
    if f.refinement.tiny(len(sol.src), len(sol.ref)):

        def obs(provider, idx, cloud):
            return [cloud["src_points"], cloud["ref_points"]]

        with patch.object(f.refinement, "raw_for", obs):
            zoom = f.zoom(object(), i, y)
            _, second, _ = v.propose(
                zoom, net, f.collate(zoom, net, 2), False, override=tag
            )
            second.pref = "z_"
            second.z = {"z_" + k: value for k, value in second.z.items()}
            q, *_ = second.run(tag, penalty=0.0, adjust=False)
            out, method, search, _ = v.b.SparseReplay(object(), i, y).run(out, q)
            flags.update(sparse=method, search=bool(search))
    last = v.pipeline.recover(
        y, dict(source_to_reference=out.tolist()), v.b.configuration()[1]
    )
    stages = np.stack([z["native"], z[tag], fit, last["source_to_reference"]])
    cap.update(
        stages=stages,
        bank=bank,
        nc=z["native_corr"],
        fc=z[tag + "_corr"],
        branch=tag,
        xyz=f.xyz_digest(x),
        idx=i,
    )
    assert len(bank) == len(cap["logit"]) == len(cap["support"])
    assert mode=="main"
    return cap
