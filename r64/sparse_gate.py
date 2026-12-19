def tiny(ns, nr):
    return (ns <= 512) & (nr >= 4 * ns)


def choose(stats, rule):
    a, b = stats
    if rule == "two_way":
        return bool((b[3:5] >= a[3:5]).all() and (b[3:5] > a[3:5]).any())
    if rule == "mutual":
        return bool((b[3:6] >= a[3:6]).all() and b[5] > a[5])
    if rule == "margin":
        return bool((b[3:6] >= a[3:6]).all() and b[3] > a[3] + 0.05 and b[5] > a[5])
    if rule == "scales":
        return bool(
            (b.reshape(3, 3)[:, :2] >= a.reshape(3, 3)[:, :2]).all() and b[5] > a[5]
        )
    raise ValueError(rule)
