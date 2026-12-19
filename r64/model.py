"""Load the frozen numerical heads without any training or test predictions."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def configuration(motion=True, custom_dir=None):
    conf = json.loads((ROOT / "configs/r64.json").read_text())

    def read(name):
        if custom_dir is not None and name in ("motion_ranker", "motion_prior"):
            custom = Path(custom_dir) / (name + ".npz")
            if name == "motion_ranker" or custom.is_file():
                with np.load(custom, allow_pickle=False) as f:
                    return dict(f)
        path = ROOT / "weights/r64" / (name + ".npz")
        if hashlib.sha256(path.read_bytes()).hexdigest() != conf["weights"][name]:
            raise ValueError("Model checksum mismatch for " + name)
        with np.load(path, allow_pickle=False) as f:
            return dict(f)

    local = (
        read("rotation"),
        conf["rotation"],
        read("translation"),
        conf["translation"],
    )
    adjust = (
        local,
        read("joint"),
        read("metric_ridge"),
        None,
        conf["axes"],
        (read("tilt_ridge"), conf["tilt"]),
    )
    scale = (read("sparse"), conf["scale"])
    sparse = (
        read("plane_ranker"),
        conf["retry_threshold"],
        conf["guard"],
        conf["plane"],
    )
    retry = (
        (read("motion_prior")["final"], read("motion_ranker"), conf["motion"], True)
        if motion
        else None
    )
    return ((adjust, scale), sparse), retry


def network(lock, capture=True):
    import torch

    from crossreg.runtime import check_digest, load_model, load_refiner

    from .matching import accelerate

    torch.set_num_threads(2)
    torch.manual_seed(lock["seed"])
    np.random.seed(lock["seed"])
    for name in ["native.pt", "overlap.pt", "verifier.pt"]:
        check_digest(ROOT / "weights" / name, lock["weights"][name])
    model, cfg = load_model()
    return accelerate((model.eval(), cfg, lock["limits"], load_refiner()), capture)
