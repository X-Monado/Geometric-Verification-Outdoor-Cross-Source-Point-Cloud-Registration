import numpy as np


def score(y):
    return y @ np.array([0.35, 0.25, 0.2, 0.2])
