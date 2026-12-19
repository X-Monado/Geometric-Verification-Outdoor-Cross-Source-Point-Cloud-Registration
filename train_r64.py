"""Rebuild the KITTI training candidates and refit the dense recovery ranker."""

import argparse
import json
from pathlib import Path
import numpy as np
from r64.motion import Cloud, deviation, eligible, learn
from r64.ranking import fit
from r64.model import ROOT
from r64.metrics import error


def collect(args):
    from crossreg.runtime import settings, check_digest, dataset, metadata_path
    from r64.model import configuration, network
    from r64.pipeline import stream

    paths, lock = settings(args.paths)
    meta = metadata_path("kitti", "train", paths)
    protocol = json.loads((ROOT / "training/final_stage_protocol.json").read_text())
    check_digest(meta, protocol["metadata_hashes"][meta.name])
    ds = dataset("kitti", "train", paths)
    positions = {index: j for j, index in enumerate(ds.indices)}
    split = json.loads((ROOT / "training/r64_indices.json").read_text())[: args.count]
    seq = np.array([int(r["seq_id"]) for r in ds.rows])
    if set(seq) != set(range(6)):
        raise ValueError("Expected training sequences 00 through 05")
    truth = np.stack([r["transform"] for r in ds.rows])
    # Each training pair uses a motion prior fitted on the other five sequences.
    prior = {str(k): learn(truth[seq != k]) for k in range(6)}
    prior["final"] = learn(truth)
    np.savez(args.output / "motion_prior.npz", **prior)
    net = network(lock)
    cfg = configuration(motion=False)
    records = []
    indices = [positions[i] for i in split]
    for j, (key, out) in enumerate(stream(ds, indices, net, cfg)):
        idx = split[j]
        base = np.asarray(out["source_to_reference"])
        model = prior[str(seq[idx])]
        if deviation(base, model) <= 0.78:
            continue
        sample = ds[positions[idx]]
        if key != sample["pair_id"]:
            raise ValueError("Candidate pair order changed")
        src, ref = [sample[f + "_points"].astype(float) for f in ("src", "ref")]
        if not eligible(src, ref):
            continue
        cloud = Cloud(src, ref, model)
        poses = cloud.candidates(base)
        X = np.stack([cloud.describe(p) for p in poses])
        E = np.array([error(p, truth[idx]) for p in poses])
        records.append((j, X, E))
    if not records:
        raise ValueError("No eligible candidates. Use a larger training sample.")
    ids, X, E = map(np.stack, zip(*records))
    np.savez_compressed(
        args.output / "training_features.npz", ids=ids, X=X, E=E, sequence=seq[split]
    )
    return dict(ids=ids, X=X, E=E, sequence=seq[split])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paths", type=Path, default=ROOT / "configs/paths.local.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--features", type=Path, help="Previously collected training_features.npz"
    )
    group.add_argument(
        "--count", type=int, help="Use a prefix for a training smoke test"
    )
    args = parser.parse_args()
    if args.count is not None and not 1 <= args.count <= 540:
        parser.error("Use 1 to 540 training pairs")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.features:
        with np.load(args.features, allow_pickle=False) as f:
            z = {k: f[k] for k in ("sequence", "ids", "X", "E")}
    else:
        z = collect(args)
    if not set(z["sequence"]).issubset(range(6)):
        raise ValueError("Expected training sequences 00 through 05")
    reg = fit(z, np.ones(len(z["ids"]), dtype=bool))
    np.savez_compressed(args.output / "motion_ranker.npz", **reg)
    print(
        "Fitted recovery ranker on",
        len(z["ids"]),
        "eligible pairs out of",
        len(z["sequence"]),
    )


if __name__ == "__main__":
    main()
