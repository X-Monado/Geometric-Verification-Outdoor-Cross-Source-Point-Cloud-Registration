"""Recompute archived metrics from poses and pair records with NumPy. No CUDA or dataset needed."""
from pathlib import Path
import argparse
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent / "evidence"


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as fd:
        return list(csv.DictReader(fd))


def audit(key, row):
    pairs = read(key + "_pairs")
    groups = np.array([r["group"] for r in pairs])

    def col(name):
        return np.array([float(r[name] or "nan") for r in pairs])

    with np.load(ROOT / (key + "_poses.npz"), allow_pickle=False) as z:
        np.testing.assert_array_equal(z["index"], col("idx"))
        np.testing.assert_array_equal(z["pair"], [r["pair"] for r in pairs])
        a, b = z["prediction"], z["truth"]
    rre = np.degrees(np.arccos(np.clip(
        ((a[:, :3, :3] * b[:, :3, :3]).sum(axis=(1, 2)) - 1) / 2, -1, 1
    )))
    rte = np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1)
    np.testing.assert_allclose(rre, col("rre"), atol=1e-7, rtol=0)
    np.testing.assert_allclose(rte, col("rte"), atol=1e-7, rtol=0)
    indoor = key == "3DMatch"
    all_rows = np.ones(len(pairs), dtype=bool)
    if indoor:
        # RMSE requires benchmark information matrices. Use the stored scalar.
        valid = np.isfinite(col("rmse"))
        hit = valid & (col("rmse") < 0.2)
    else:
        valid = all_rows
        deg, metres = (5., 2.) if key == "kitti" else (2., 0.5)
        hit = (rre < deg) & (rte < metres)
    np.testing.assert_array_equal(valid, np.isfinite(col("ok")))
    np.testing.assert_array_equal(hit, col("ok") == 1)
    ir = col("inliers") / np.maximum(1, col("matches"))
    fmr = ir > 0.05
    np.testing.assert_allclose(ir * 100, col("ir"), atol=1e-7)
    np.testing.assert_array_equal(fmr * 100, col("fmr"))

    def check(ref, mask, macro):
        def avg(stat, ok):
            sel = mask & ok
            if macro:
                return np.mean([stat[sel & (groups == g)].mean() for g in np.unique(groups[sel])])
            return stat[sel].mean()

        v, s = mask & valid, mask & hit
        values = {
            "输入对": mask.sum(), "有效对": v.sum(), "成功": s.sum(), "失败": v.sum() - s.sum(),
            "RR": avg(hit, valid), "逐对 RR": hit[v].mean(),
            "IR": avg(ir, all_rows), "FMR": avg(fmr, all_rows),
            "成功 RRE °": avg(rre, hit), "成功 RTE cm": avg(rte, hit) * 100,
            "全量 RRE °": avg(rre, valid), "全量 RTE cm": avg(rte, valid) * 100,
        }
        for k, val in values.items():
            np.testing.assert_allclose(val, float(ref[k]), atol=1e-7, rtol=1e-8,
                                       err_msg=f"{key} {ref['范围']} {k}")
        return values

    result = check(row, all_rows, indoor)
    parts = [r for r in read("sequences") if r["数据集"] == row["数据集"]]
    np.testing.assert_array_equal(sorted(r["范围"] for r in parts), np.unique(groups))
    for part in parts:
        check(part, groups == part["范围"], False)
    print(f"{row['数据集']:18s}  {hit.sum():4d}/{valid.sum():4d}  "
          f"RR {result['RR']:.2%}  IR {result['IR']:.2%}  FMR {result['FMR']:.2%}")


def audit_groups(row):
    """Check public aggregate tables with each benchmark's own denominator."""
    name = row["数据集"]
    parts = [r for r in read("sequences") if r["数据集"] == name]
    for field in ("输入对", "有效对", "成功", "失败"):
        np.testing.assert_equal(sum(int(r[field]) for r in parts), int(row[field]))
    for r in [row] + parts:
        np.testing.assert_equal(int(r["有效对"]), int(r["成功"]) + int(r["失败"]))
        np.testing.assert_allclose(int(r["成功"]) / int(r["有效对"]), float(r["逐对 RR"]))
    measures = {"RR": "有效对", "IR": "输入对", "FMR": "输入对",
                "成功 RRE °": "成功", "成功 RTE cm": "成功",
                "全量 RRE °": "有效对", "全量 RTE cm": "有效对"}
    for key, field in measures.items():
        values = [float(r[key]) for r in parts]
        weights = None if name == "3DMatch" else [int(r[field]) for r in parts]
        np.testing.assert_allclose(np.average(values, weights=weights), float(row[key]),
                                   atol=1e-8, rtol=0, err_msg=f"{name} {key}")
    print(f"{name:18s}  {row['成功']}/{row['有效对']}  RR {float(row['RR']):.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Local archive of per-pair CSV and NPZ files")
    args = parser.parse_args()
    if args.records:
        ROOT = args.records
    for record in read("summary"):
        if args.records:
            audit({"KITTI-CrossSource": "kitti", "Cross3DReg": "cross3dreg",
                   "3DMatch": "3DMatch"}[record["数据集"]], record)
        else:
            audit_groups(record)
    print("PASS: pose and pair checks." if args.records else "PASS: public aggregate tables agree.")
