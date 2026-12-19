import numpy as np

from crossreg.runtime import cuda
from outdoor_registration.data import read_xyz

from .angular_correction import correction, supported
from .axes import correct
from .feedback import feedback
from .forest import predict
from .graph import graph_batch
from .observations import observation, rotate
from .plane import flipped, orientation
from .recovery import recover
from .regression import forecast
from .sparse_gate import tiny
from .tilt import rotate as apply_tilt
from .translation import update as shift
from .verification import verify_switch
from .view_features import describe


def adjust(src, ref, native, fb, base, plane, config):
    previous, joint, ridge, bal, choice, extra = config
    rot, rule, trans, spec = previous
    data = observation(src, ref, native, fb, base, plane)
    if data is None or not supported(data[0]):
        return base, False
    f, frame = data
    r = correction(f, rot["prior"], predict(f[None], rot)[0], rule)
    v = shift(predict(f[None], trans)[0], spec["rule"])
    b = base.copy()
    b[:3, :3] = rotate(base[:3, :3], frame, r)
    if np.linalg.norm(v) > spec["cut"]:
        b[:3, 3] += frame @ v
    if len(src) <= 512:
        return b, False
    x = describe(src, ref, b, frame, f)[None]
    o = predict(x, joint)
    # R59-D is exactly the R58 rotation with the new metric correction.
    other = forecast(x, bal) if bal is not None else o
    pose = correct(
        b[None], frame[None], np.array([True]), o, other, forecast(x, ridge), choice
    )[0]
    if extra is not None:

        head, action = extra
        pose = apply_tilt(
            pose[None], frame[None], np.array([True]), forecast(x, head), *action
        )[0]
    return pose, True


def raw_for(ds, i, sample):
    if not tiny(len(sample["src_points"]), len(sample["ref_points"])):
        return None
    m = ds.rows[ds.indices[i]]
    return [read_xyz(ds.path(m[k])) for k in ("pcd0", "pcd1")]


__all__ = [
    "adjust",
    "raw_for",
    "cuda",
    "feedback",
    "graph_batch",
    "orientation",
    "flipped",
    "recover",
    "verify_switch",
    "tiny",
]
