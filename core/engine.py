from pathlib import Path
import json,hashlib
import numpy as np
B=Path(__file__).resolve().parent
def decision():
    path = B / "selection.json"
    config = json.loads(path.read_text())
    assert (
        config["policy"] == hashlib.sha256((B / "policy.py").read_bytes()).hexdigest()
    )
    return config


def metric_pose(pose, scale):
    q = np.array(pose, dtype=float)
    q[:3, 3] /= scale
    return q
