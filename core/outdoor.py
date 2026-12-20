import torch, numpy as np
import front as f, back as b, policy
from engine import decision,metric_pose
from r64 import pipeline
def propose(x, net, rank_rule, override=None):
    model, _, _, head = net
    i = int(x["metadata_index"])
    native = model(f.cuda(f.collate(x, net, 2)))
    learned, _, support, score = f.predict(model, head, native, i)
    bank = f.gen(native, i)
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
        tag = policy.choose(state, rank_rule)
    out = learned
    if tag == "count" and int(support.argmax()) != int(score.argmax()):
        out = f.from_prior(model, head, native, bank[support.argmax()])
    data = {
        "xyz": f.xyz_digest(x),
        "native": f.pose(native),
        tag: f.pose(out),
        tag + "_corr": f.corr(out),
    }
    solver = b.Solve(x, data, "", net)
    solver.network = (native, None)
    return tag, solver, data


@torch.no_grad()
def register(x, net, config, ds=None, scale=1.0):
    """x needs only XYZ, features and a deterministic index. ds supplies raw XYZ for the tiny branch."""
    x = {
        k: x[k]
        for k in [
            "ref_points",
            "src_points",
            "ref_feats",
            "src_feats",
            "metadata_index",
        ]
    }
    i = int(x["metadata_index"])
    tag, solver, data = propose(x, net, config["rank"])
    if config["anchor"] in ("free", "fixed"):
        loosen = config["anchor"] == "free"
    else:
        free = solver.fit(data[tag].astype(float), 0.0)
        loosen = policy.relax(
            policy.quality(data, solver.src, tag, free), config["anchor"]
        )
    pen = 0.0 if loosen else 0.05
    p, flags, _, _ = solver.run(tag, penalty=pen)
    flags.update(sparse="off", search=False)
    if f.refinement.tiny(len(solver.src), len(solver.ref)):
        if ds is None:
            raise ValueError("need raw XYZ for sparse input")
        zoom = f.zoom(ds, i, x)
        _, second, _ = propose(zoom, net, config["rank"], override=tag)
        second.pref = "z_"
        second.z = {"z_" + key: y for key, y in second.z.items()}
        q, zflags, _, _ = second.run(tag, penalty=pen, adjust=False)
        p, method, search, _ = b.SparseReplay(ds, i, x).run(p, q)
        flags.update(sparse=method, search=bool(search))
    last = pipeline.recover(
        x, dict(source_to_reference=p.tolist()), b.configuration()[1]
    )
    flags.update(trigger=bool(last["motion_retry"]), motion=last["motion_choice"])
    pose = metric_pose(last["source_to_reference"], scale)
    return dict(
        correspondences=data[tag+'_corr'], pose=pose.tolist(), branch=tag + ("_free" if loosen else "_fixed"), flags=flags
    )
