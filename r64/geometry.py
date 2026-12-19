def transformed(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]
