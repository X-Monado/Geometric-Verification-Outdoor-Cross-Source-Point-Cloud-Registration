"""Entry point for XYZ registration. One process per CUDA device, one pair at a time."""

from pathlib import Path
import os, sys, hashlib, json, argparse, random, pickle
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "core"), str(ROOT / "outdoor_registration/vendor")]
from crossreg.runtime import dataset, metadata_path, check_digest
from outdoor_registration.data import voxelize
import front as f, indoor, outdoor, teacher68, engine, fast
from r64 import model

CONFIG = json.loads((ROOT / "configs/evaluation.json").read_bytes())


def seed():
    random.seed(68031)
    np.random.seed(68031)
    torch.manual_seed(68031)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False


def validate(cloud):
    a = np.ascontiguousarray(cloud, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != 3 or len(a) < 14 or not np.isfinite(a).all():
        raise ValueError("Expected at least 14 finite XYZ entries per cloud in metres")
    return a


class Registration:
    def __init__(self, profile):
        if profile not in ("R70", "R74"):
            raise ValueError(profile)
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA-enabled torch environment is required.")
        seed()
        self.profile = profile
        if profile == "R70":
            torch.cuda.set_per_process_memory_fraction(0.24)
            self.net = model.network(CONFIG)
            fast.install(self.net[0])
            self.policy = engine.decision()
        else:
            for name in ("geotransformer-3dmatch.pth.tar", "overlap.pt", "verifier.pt"):
                check_digest(ROOT / "weights" / name, CONFIG["weights"][name])
            self.net = teacher68.start()
        for part in (self.net[0], self.net[3].overlap, self.net[3].verifier):
            part.eval().requires_grad_(False)

    @torch.no_grad()
    def prepared(self, x, provider=None):
        if self.profile != "R70":
            raise ValueError("Outdoor adapter only")
        with fast.spatial():
            z = outdoor.register(x, self.net, self.policy, provider, 1.0)
        return dict(
            pose=np.asarray(z["pose"]),
            matches=z["correspondences"],
            flags=z["flags"],
            branch=z["branch"],
        )

    @torch.no_grad()
    def align(
        self, source, reference, index=0, voxelized=False, cap=30000, raw_pair=None
    ):
        """Return the source-to-reference pose in metres and N x 7 [source,ref,score] matches.
        If voxelized is True and sparse recovery is needed, supply raw_pair=(raw_source,raw_reference).
        """
        src, ref = validate(source), validate(reference)
        if index < 0:
            raise ValueError("index must be nonnegative")
        if not voxelized:
            raw_pair = (src, ref)
            spacing = 0.30 if self.profile == "R70" else 0.025
            src, ref = [validate(voxelize(a, spacing)) for a in (src, ref)]
        if self.profile == "R74":
            x, batch = indoor.inputs(ref, src, index, self.net, cap=cap)
            with fast.spatial():
                raw = teacher68.forward(self.net[0], f.cuda(batch))
                pose, c, flags, _, _ = indoor.opt(x, self.net, raw)
            corr = c.astype(float)
            corr[:, :6] /= 12.0
            return dict(
                pose=indoor.g.meter(pose),
                matches=corr,
                flags=flags,
                branch="quick" if flags["quick"] else "verify",
            )
        x = dict(metadata_index=index)
        for key, a in [("src", src), ("ref", ref)]:
            if cap and len(a) > cap:
                rng = np.random.RandomState(
                    7351 + index + (100000 if key == "src" else 0)
                )
                a = a[np.sort(rng.choice(len(a), cap, replace=False))]
            x[key + "_points"] = a
            x[key + "_feats"] = np.ones((len(a), 1), np.float32)
        if not f.refinement.tiny(len(x["src_points"]), len(x["ref_points"])):
            return self.prepared(x)
        if raw_pair is None:
            raise ValueError(
                "Sparse recovery needs the original full-resolution clouds."
            )
        raw = [validate(m) for m in raw_pair]
        with patch.object(f.refinement, "raw_for", lambda ds, i, obs: raw):
            return self.prepared(x, object())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--profile", choices=["R70", "R74"], required=True)
    p.add_argument("--src", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--voxelized", action="store_true")
    p.add_argument("--out", default="pose.npz")
    o = p.parse_args()
    pred = Registration(o.profile).align(
        np.load(o.src, allow_pickle=False),
        np.load(o.ref, allow_pickle=False),
        o.index,
        o.voxelized,
    )
    np.savez_compressed(
        o.out, pose=pred["pose"], matches=pred["matches"], branch=pred["branch"]
    )
    print(pred["pose"], pred["branch"], len(pred["matches"]))


if __name__ == "__main__":
    main()
