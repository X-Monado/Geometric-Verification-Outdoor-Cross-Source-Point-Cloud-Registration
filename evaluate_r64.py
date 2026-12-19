"""Evaluate checked R64 on the official KITTI-CrossSource or Cross3DReg split."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from r64.metrics import error, summarize
from r64.model import ROOT, configuration, network


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--domain", choices=["cross3dreg", "kitti"], required=True)
    ap.add_argument("--split", choices=["test", "val"], default="test")
    ap.add_argument("--paths", type=Path, default=ROOT / "configs/paths.local.json")
    ap.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New directory for the JSONL predictions and summary",
    )
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--count", type=int)
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 13))
    ap.add_argument(
        "--no-motion", action="store_true", help="Disable dense vehicle recovery (R63)"
    )
    ap.add_argument("--eager", action="store_true", help="Disable CUDA graph capture")
    ap.add_argument(
        "--motion-weights", type=Path, help="Experiment directory from train_r64.py"
    )
    a = ap.parse_args()
    if a.motion_weights and a.no_motion:
        ap.error("Use either custom motion weights or --no-motion")
    if a.output.exists():
        ap.error("Please choose a new output directory")
    if a.first < 0 or (a.count is not None and a.count < 1):
        ap.error("Invalid sample range")
    from crossreg.runtime import settings, check_digest, metadata_path, dataset
    from r64.pipeline import stream

    paths, lock = settings(a.paths)
    meta = metadata_path(a.domain, a.split, paths)
    check_digest(meta, lock["metadata_hashes"][a.domain + "/" + meta.name])
    ds = dataset(a.domain, a.split, paths)
    end = len(ds) if a.count is None else a.first + a.count
    if end > len(ds) or a.first >= end:
        ap.error("Requested range is outside the split")
    indices = range(a.first, end)
    cfg = configuration(motion=not a.no_motion, custom_dir=a.motion_weights)
    net = network(lock, capture=not a.eager)
    variant = "R63" if a.no_motion else "R64 checked"
    if a.motion_weights:
        variant = "R64 custom"
    a.output.mkdir(parents=True)
    tmp = a.output / "poses.partial"
    errors = []
    start = perf_counter()
    with tmp.open("x") as f:
        for j, (key, result) in enumerate(
            stream(ds, indices, net, cfg, workers=a.workers)
        ):
            index = indices[j]
            row = ds.rows[ds.indices[index]]
            r, t = error(result["source_to_reference"], row["transform"])
            errors.append((r, t))
            item = dict(
                domain=a.domain,
                split=a.split,
                index=index,
                pair=key,
                sequence=int(row["seq_id"]),
                variant=variant,
                rre_deg=r,
                rte_m=t,
                **result
            )
            print(json.dumps(item, allow_nan=False), file=f, flush=True)
            if (j + 1) % 50 == 0:
                print(j + 1, len(indices), flush=True)
    if len(errors) != len(indices):
        raise RuntimeError("Incomplete prediction stream")
    report = dict(
        domain=a.domain,
        split=a.split,
        variant=variant,
        first=a.first,
        expected=len(ds),
        complete=len(errors) == len(ds),
        elapsed_s=perf_counter() - start,
        primary=summarize(errors, lock["primary"][a.domain]),
        strict=summarize(errors, lock["strict"]),
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    tmp.rename(a.output / "poses.jsonl")
    (a.output / "summary.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    main()
