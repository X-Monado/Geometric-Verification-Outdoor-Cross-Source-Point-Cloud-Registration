"""Optional inference-only transport for the R64 model. Does not change checkpoints."""

import ctypes, subprocess, hashlib, os, tempfile
from pathlib import Path
from functools import lru_cache
from types import MethodType
import torch


@lru_cache(None)
def load_cuda(cap):
    source = Path(__file__).with_name("sinkhorn.cu")
    path = source.parent / (
        ".cuda_"
        + cap
        + "_"
        + hashlib.sha256(source.read_bytes()).hexdigest()[:12]
        + ".so"
    )
    if not path.exists():
        with tempfile.TemporaryDirectory(dir=path.parent) as td:
            tmp = Path(td) / "model.so"
            subprocess.run(
                [
                    "nvcc",
                    "-O3",
                    "-arch=sm_" + cap,
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    str(source),
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            os.replace(tmp, path)
    lib = ctypes.CDLL(str(path))
    fn = lib.normalize
    fn.nearest = lib.nearest
    fn.nearest.argtypes = [ctypes.c_void_p] * 4 + [
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    fn.nearest.restype = ctypes.c_int
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


def fused(s, mu, nu, steps):
    b = len(s)
    assert (
        s.shape == (b, 129, 129) and mu.shape == nu.shape == (b, 129) and 0 < b <= 256
    )
    assert all(
        x.is_cuda
        and x.device == s.device
        and x.dtype == torch.float32
        and x.is_contiguous()
        for x in (s, mu, nu)
    )
    u, v = torch.empty_like(mu), torch.zeros_like(nu)
    with torch.cuda.device(s.device):
        fn = load_cuda("%d%d" % torch.cuda.get_device_capability(s.device))
        err = fn(
            *(x.data_ptr() for x in (s, mu, nu, u, v)),
            b,
            steps,
            torch.cuda.current_stream().cuda_stream
        )
    if err:
        raise RuntimeError("CUDA Sinkhorn returned %s" % err)
    return u, v


def install(model):
    ot = model.optimal_transport
    original = ot.log_sinkhorn_normalization
    load_cuda("%d%d" % torch.cuda.get_device_capability())

    def norm(self, s, mu, nu):
        if (
            self.training
            or torch.is_grad_enabled()
            or s.shape[1:] != (129, 129)
            or not 0 < len(s) <= 256
            or s.dtype != torch.float32
            or not s.is_cuda
        ):
            return original(s, mu, nu)
        u, v = fused(
            s.contiguous(), mu.contiguous(), nu.contiguous(), self.num_iterations
        )
        return s + u.unsqueeze(2) + v.unsqueeze(1)

    ot.log_sinkhorn_normalization = MethodType(norm, ot)


def nearest(queries, points):
    import numpy as np
    from scipy.spatial import cKDTree

    assert (
        queries.dtype == torch.float64 and queries.is_cuda and queries.is_contiguous()
    )
    assert queries.ndim == 2 and queries.shape[1] == 3 and len(queries) > 0
    assert points.ndim == 2 and points.shape[1] == 3 and len(points) > 0
    idx = cKDTree(points, leafsize=32).indices
    # Fill the final packet with real duplicates. Only the minimum distance is used.
    ids = np.pad(idx, (0, (-len(idx)) % 64), mode="edge")
    buf = np.ascontiguousarray(
        points[ids].reshape(-1, 64, 3).transpose(0, 2, 1), dtype=np.float64
    )
    bounds = np.concatenate([buf.min(2), buf.max(2)], axis=1).T.copy()
    with torch.cuda.device(queries.device):
        data = torch.as_tensor(buf, device=queries.device)
        boxes = torch.as_tensor(bounds, device=queries.device)
        d2 = queries.new_empty(len(queries))
        fn = load_cuda(
            "%d%d" % torch.cuda.get_device_capability(queries.device)
        ).nearest
        err = fn(
            *(x.data_ptr() for x in (queries, data, boxes, d2)),
            len(queries),
            len(data),
            torch.cuda.current_stream().cuda_stream
        )
        if err:
            raise RuntimeError("CUDA nearest returned %s" % err)
    return d2


def fine(moved, memory):
    from r64.feedback_ops import fine_support

    if (
        len(memory["points"]) < 512
        or moved.numel() < 3 * 16384
        or not moved.is_cuda
        or moved.dtype != torch.float64
    ):
        return _reference(moved, memory)
    d2 = nearest(moved.reshape(-1, 3).contiguous(), memory["points"]).view(
        moved.shape[:2]
    )
    values = []
    for r in (0.3, 0.6, 1.2, 2.4):
        values.extend(
            [(d2 < r**2).double().mean(1), torch.exp(-0.5 * d2 / r**2).mean(1)]
        )
    return torch.stack(values, 1)


from contextlib import contextmanager


@contextmanager
def spatial():
    # Use only during single-model evaluation (the public pipeline serializes GPU work).
    from r64 import feedback_ops

    global _reference
    _reference = feedback_ops.fine_support
    if _reference is fine:
        raise RuntimeError("Nested spatial patch")
    feedback_ops.fine_support = fine
    try:
        yield
    finally:
        feedback_ops.fine_support = _reference
