"""Evaluation on original benchmark splits. No GT is passed into the estimator."""

from registration import *
from geotransformer.datasets.registration.threedmatch.utils import (
    get_gt_logs_and_infos,
    get_num_fragments,
    compute_transform_error,
)
from collections import defaultdict
import csv
from functools import lru_cache


@lru_cache(None)
def ground(root, name):
    return get_gt_logs_and_infos(
        str(root / "metadata/benchmarks/3DMatch" / name), get_num_fragments(name)
    )


def benchmark(paths, d):
    root = Path(paths[d]).expanduser().resolve()
    if d == "3DMatch":
        path = root / "metadata/3DMatch.pkl"
        check_digest(path, CONFIG["metadata_hashes"]["3DMatch/3DMatch.pkl"])
        return pickle.loads(path.read_bytes())
    path = metadata_path(d, "test", paths)
    check_digest(path, CONFIG["metadata_hashes"][d + "/" + path.name])
    return dataset(d, "test", paths)


def predict(model, d, ds, i, paths):
    if d == "3DMatch":
        m = ds[i]
        root = Path(paths[d]).expanduser().resolve()

        def cloud(key):
            file = (root / "data" / m[key]).resolve()
            if (root / "data").resolve() not in file.parents:
                raise ValueError("unexpected path")
            return torch.load(file, map_location="cpu", weights_only=False)

        z = model.align(cloud("pcd1"), cloud("pcd0"), i, True)
        scene = m["scene_name"]
        left, right = int(m["frag_id0"]), int(m["frag_id1"])
        key = f"{scene}/{left}_{right}"
        t = np.eye(4)
        t[:3, :3] = m["rotation"]
        t[:3, 3] = m["translation"].reshape(3)
        table, poses, infos = ground(root, scene)
        k = int(table[left, right])
        rmse = (
            None
            if k < 0
            else float(
                np.sqrt(
                    max(
                        0.0,
                        compute_transform_error(
                            poses[k]["transform"], infos[k]["covariance"], z["pose"]
                        ),
                    )
                )
            )
        )
    else:
        x = ds[i]
        t = x.pop("transform").astype(float)
        z = model.prepared(
            {
                k: x[k]
                for k in (
                    "ref_points",
                    "src_points",
                    "ref_feats",
                    "src_feats",
                    "metadata_index",
                )
            },
            ds,
        )
        key, scene = x["pair_id"], str(x["sequence"]).zfill(2)
        rmse = None
    p = z["pose"]
    rre = float(
        np.rad2deg(np.arccos(np.clip(((p[:3, :3] * t[:3, :3]).sum() - 1) / 2, -1, 1)))
    )
    rte = float(np.linalg.norm(p[:3, 3] - t[:3, 3]))
    if d == "3DMatch":
        ok = None if rmse is None else int(rmse < 0.2)
    else:
        a, b = CONFIG["primary"][d]
        ok = int(rre < a and rte < b)
    c = z["matches"].astype(float)
    err = np.linalg.norm(c[:, :3] @ t[:3, :3].T + t[:3, 3] - c[:, 3:6], axis=1)
    n = int((err < (0.1 if d == "3DMatch" else 1.0)).sum())
    ir = n / max(len(c), 1)
    return z, dict(
        index=i,
        pair=key,
        scene=scene,
        branch=z["branch"],
        ok=ok,
        RRE_deg=rre,
        RTE_m=rte,
        RMSE_m=rmse,
        IR=100 * ir,
        FMR=100.0 * (ir > 0.05),
        matches=len(c),
        inliers=n,
    )


def summary(rows, d):
    def avg(k, accepted):
        groups = defaultdict(list)
        for r in rows:
            if accepted(r):
                groups[r["scene"] if d == "3DMatch" else "all"].append(r[k])
        if not groups:
            return None
        return float(np.mean([np.mean(s) for s in groups.values()]))

    valid = lambda r: r["ok"] is not None
    success = lambda r: r["ok"] == 1
    allrows = lambda r: True
    rr = avg("ok", valid)
    return dict(
        pairs=len(rows),
        eligible=sum(map(valid, rows)),
        hits=sum(map(success, rows)),
        RR=100 * rr if rr is not None else None,
        success_RRE=avg("RRE_deg", success),
        success_RTE=avg("RTE_m", success),
        all_RRE=avg("RRE_deg", valid),
        all_RTE=avg("RTE_m", valid),
        IR=avg("IR", allrows),
        FMR=avg("FMR", allrows),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("domain", choices=["kitti", "cross3dreg", "3DMatch"])
    ap.add_argument("--paths", default="configs/paths.local.json")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--smoke", action="store_true")
    o = ap.parse_args()
    paths = json.loads(Path(o.paths).read_bytes())
    d = o.domain
    ds = benchmark(paths, d)
    net = Registration("R74" if d == "3DMatch" else "R70")
    dest = Path(o.out) / (d + ("_smoke" if o.smoke else "_full"))
    dest.mkdir(exist_ok=True, parents=True)
    ref = (
        json.loads((ROOT / "tests/expected.json").read_bytes())[d] if o.smoke else None
    )
    ids = [int(i) for i in ref] if o.smoke else range(len(ds))
    rows = []
    poses = []
    with (dest / "pairs.csv").open("w", newline="") as fd:
        for i in ids:
            z, q = predict(net, d, ds, i, paths)
            if o.smoke:
                target = ref[str(i)]
                assert q["pair"] == target["pair"]
                err = np.max(np.abs(z["pose"] - target["pose"]))
                print(
                    i, q["pair"], z["branch"], z["flags"], "max_delta", err, flush=True
                )
                np.testing.assert_allclose(z["pose"], target["pose"], atol=1e-5, rtol=0)
                assert (
                    q["ok"] == target["ok"]
                    and q["matches"] == target["matches"]
                    and q["inliers"] == target["inliers"]
                )
            if not rows:
                writer = csv.DictWriter(fd, fieldnames=list(q))
                writer.writeheader()
            writer.writerow(q)
            rows.append(q)
            poses.append(z["pose"])
            if len(rows) % 50 == 0:
                print(len(rows), "/", len(ids), flush=True)
                fd.flush()
    out = summary(rows, d)
    np.savez_compressed(dest / "poses.npz", pose=np.stack(poses), index=list(ids))
    (dest / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
