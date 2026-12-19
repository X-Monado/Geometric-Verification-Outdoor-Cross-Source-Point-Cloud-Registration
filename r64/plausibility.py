def bad(x, tol):
    # |lateral|, discrepancy in depth, ground height, fraction forward, dominant tilt
    return (
        (x[..., 34] > tol)
        | (x[..., 36] > tol * 1.4)
        | (x[..., 39] > tol * 0.6)
        | (x[..., 43] < 0.6)
        | (x[..., 50] < 0.60)
    )
