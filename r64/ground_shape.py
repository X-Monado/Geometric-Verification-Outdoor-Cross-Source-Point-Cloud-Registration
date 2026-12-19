def flat(obs, settings):
    height, asym, only_gross = settings
    return (
        (obs[..., 0] < height)
        & (obs[..., 1] > asym * obs[..., 0])
        & (obs[..., 1] > 0.14)
    )
