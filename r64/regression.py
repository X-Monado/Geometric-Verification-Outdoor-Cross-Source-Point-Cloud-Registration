import numpy as np

from .forest import predict


def forecast(x, params):
    if "root" in params:
        return predict(x, params)
    v = np.clip((x.astype(float) - params["center"]) / params["scale"], -4, 4)
    return np.clip(
        v @ params["coef"] + params["bias"], -params["limit"], params["limit"]
    )
