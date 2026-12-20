"""Replay the 768-step outdoor adaptation from the frozen training initialization."""

from registration import (
    ROOT,
    CONFIG,
    f,
    torch,
    np,
    seed,
    check_digest,
    dataset,
    pickle,
    json,
    argparse,
    Path,
)
from crossreg.runtime import load_model
from crossreg.training_loss import train_update
from outdoor_registration.loss import CoarseMatchingLoss
from concurrent.futures import ThreadPoolExecutor
import time, functools, hashlib

S = 70073
LIMITS = CONFIG["limits"]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def settings(_):
    return PATHS, CONFIG


@functools.lru_cache(None)
def meta(split):
    with (MT / "metadata" / (split + ".pkl")).open("rb") as fd:
        return pickle.load(fd)


@functools.lru_cache(None)
def outdoors(d, s):
    paths, ev = settings(ROOT / "configs/paths.local.json")
    ds = dataset(d, s, paths)
    if s != "train":
        check_digest(
            ds.metadata_path, ev["metadata_hashes"][d + "/" + ds.metadata_path.name]
        )
    else:
        info = json.loads((ROOT / "training/final_stage_protocol.json").read_text())
        check_digest(ds.metadata_path, info["metadata_hashes"][ds.metadata_path.name])
    return ds


@functools.lru_cache(10)
def points(file):
    p = (MT / "data" / file).resolve()
    assert (MT / "data").resolve() in p.parents
    a = np.asarray(torch.load(p, map_location="cpu", weights_only=False), np.float32)
    assert np.isfinite(a).all() and a.ndim == 2 and a.shape[1] == 3
    return a


def sample(split, d, i, cap=30000):
    if d in ("kitti", "cross3dreg"):
        ds = outdoors(d, split)
        x = dict(ds[i])
        if split != "train":
            assert int(x["metadata_index"]) == i
        if hasattr(ds, "cache") and len(ds.cache) > 10:
            ds.cache.clear()
        g = x.pop("transform")
    else:
        m = meta(d if split == "test" else split)[i]
        x = dict(
            pair_id=f"{m['scene_name']}/{m['frag_id0']}_{m['frag_id1']}",
            metadata_index=i,
            scene=m["scene_name"],
        )
        g = np.eye(4, dtype=np.float32)
        g[:3, :3] = m["rotation"]
        g[:3, 3] = np.asarray(m["translation"]).reshape(-1) * 12.0
        for side, k in [("ref", "pcd0"), ("src", "pcd1")]:
            x[side + "_points"] = points(m[k]) * 12.0
    for side in ["ref", "src"]:
        a = x[side + "_points"]
        if cap and len(a) > cap:
            rng = np.random.RandomState(7351 + i + (100000 if side == "src" else 0))
            a = a[np.sort(rng.choice(len(a), cap, replace=False))]
        x[side + "_points"] = np.ascontiguousarray(a, np.float32)
        x[side + "_feats"] = np.ones((len(a), 1), np.float32)
    return x, g


class Objective(torch.nn.Module):
    def __init__(self, cfg, model, isolated):
        super().__init__()
        self.circle = CoarseMatchingLoss(cfg)
        self.enabled = False
        self.isolated = isolated
        if isolated:
            self.rerun = lambda *args: model.transformer(*args)

            def capture(module, inputs):
                if self.enabled:
                    self.features = tuple(a.detach() for a in inputs)

            model.transformer.register_forward_pre_hook(capture)

    def forward(self, y):
        loss = self.circle(y)
        self.rank = 0.0
        if not self.enabled:
            return loss
        # Supervise the exact doubly normalized candidate scores before hard top-k.
        f1, f2 = y["ref_feats_c"], y["src_feats_c"]
        if self.isolated:
            assert len(self.features) == 4 and all(
                not a.requires_grad for a in self.features
            )
            f1, f2 = [
                torch.nn.functional.normalize(u.squeeze(0), p=2, dim=1)
                for u in self.rerun(*self.features)
            ]
            self.features = None
            assert f1.requires_grad
        v = 2.0 * (f1 @ f2.T)
        log_conf = v.log_softmax(0) + v.log_softmax(1)
        i, j = y["gt_node_corr_indices"].T
        weights = y["gt_node_corr_overlaps"].detach()
        positive = weights > 0.1
        if not bool(positive.any()):
            return loss
        # Retain all overlapping targets as soft positives and ignore ambiguous small overlaps.
        valid = torch.ones_like(v, dtype=torch.bool)
        valid[i[~positive], j[~positive]] = False
        logp = (
            (log_conf / 0.25)
            .masked_fill(~valid, -torch.inf)
            .flatten()
            .log_softmax(0)
            .view_as(v)
        )
        target = weights[positive].square()
        target = target / target.sum()
        rank = (target * (target.log() - logp[i[positive], j[positive]])).sum()
        self.rank = float(rank.detach())
        return loss + 0.04 * rank


def train(run):
    assert run == "isolated"
    seed()
    torch.cuda.set_per_process_memory_fraction(0.30)
    path = ROOT / "training/continuation.json"
    info = json.loads(path.read_bytes())
    assert info["init"] == sha(BASE)
    model, cfg = load_model(BASE)
    model.train()
    crit = Objective(cfg, model, run == "isolated").cuda()

    def group(name):
        return (
            0
            if name.startswith("backbone.")
            else (1 if name.startswith("transformer.") else 2)
        )

    opt = torch.optim.Adam(
        [
            dict(
                params=[p for k, p in model.named_parameters() if group(k) == j], lr=lr
            )
            for j, lr in enumerate([4e-6, 1e-5, 5e-5])
        ],
        weight_decay=1e-6,
    )
    jobs = info["jobs"]

    def batch(task):
        d, i = task
        x, g = sample("train", d, i, 18000)
        v = f.collate(x, (None, cfg, LIMITS), 2)
        v.update(transform=torch.from_numpy(g), pair_id=x["pair_id"])
        return v

    def checkpoint(step):
        return H / "weights" / f"{run}_{step}.pt"

    last = H / "train" / f"{run}.resume"
    start = 0
    if last.exists():
        old = torch.load(last, map_location="cpu", weights_only=False)
        assert old["plan"] == sha(path)
        model.load_state_dict(old["model"])
        opt.load_state_dict(old["opt"])
        start = old["step"]
        del old
    log = H / "train" / f"{run}.jsonl"
    if start:
        oldlines = log.read_text().splitlines()[:start]
        assert len(oldlines) == start
        log.write_text("\n".join(oldlines) + "\n")
    t = time.monotonic()
    with ThreadPoolExecutor(1) as pool, log.open("a" if start else "w") as fd:
        if start < N:
            next_batch = pool.submit(batch, jobs[start])
        for j in range(start, N):
            step = j + 1
            d, i = jobs[j]
            x = next_batch.result()
            if step < N:
                next_batch = pool.submit(batch, jobs[step])
            torch.manual_seed(S + step)
            np.random.seed(S + step)
            crit.enabled = run != "control" and d in ("low", "normal")
            z = train_update(model, opt, crit, f.cuda(x), step, S)
            z.update(step=step, domain=d, idx=i, ranking=crit.rank)
            fd.write(json.dumps(z, allow_nan=False) + "\n")
            fd.flush()
            if step % 32 == 0 or step == start + 1:
                print(
                    run,
                    step,
                    d,
                    round(z["loss"], 3),
                    round(crit.rank, 3),
                    round((time.monotonic() - t) / (step - start), 3),
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
            if step % 128 == 0 or step == N:
                ck = dict(
                    model=model.state_dict(),
                    step=step,
                    run=run,
                    source=info["init"],
                    plan=sha(path),
                    normalization="stacked",
                )
                if step in [384, N]:
                    tmp = checkpoint(step).with_suffix(".tmp")
                    torch.save(ck, tmp)
                    tmp.replace(checkpoint(step))
                if step < N:
                    tmp = last.with_suffix(".part")
                    torch.save(dict(**ck, opt=opt.state_dict()), tmp)
                    tmp.replace(last)
    print("done", run)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--paths", default="configs/paths.local.json")
    ap.add_argument("--init", type=Path, default=ROOT / "training/replay_768.pt")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/isolated")
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="Use a separate directory for one eight-step cycle",
    )
    args = ap.parse_args()
    PATHS = json.loads(Path(args.paths).read_bytes())
    MT = Path(PATHS["3DMatch"])
    check_digest(
        MT / "metadata/train.pkl",
        json.loads((ROOT / "training/final_stage_protocol.json").read_bytes())[
            "indoor"
        ],
    )
    BASE = args.init
    check_digest(
        BASE, json.loads((ROOT / "training/continuation.json").read_bytes())["init"]
    )
    H = args.out / ("smoke8" if args.smoke else "full768")
    N = 8 if args.smoke else 768
    for sub in ("train", "weights"):
        (H / sub).mkdir(exist_ok=True, parents=True)
    if (H / "weights" / f"isolated_{N}.pt").exists():
        raise FileExistsError("Output already complete. Use a new --out directory.")
    train("isolated")
