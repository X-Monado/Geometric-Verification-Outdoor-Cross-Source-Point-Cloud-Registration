"""Run all downstream blocks after each intervention. GT is used only for offline scoring."""

import argparse, hashlib, functools, json, os, time, traceback, multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

import front as f
from front import A, P, model, refinement
from r64 import metrics, pipeline, surfaces, sparse as sp


class NeedNetwork(Exception):
    pass


@functools.lru_cache(None)
def configuration():
    return model.configuration()


class Solve:
    def __init__(self, x, z, pref, net):
        self.x, self.z, self.pref, self.net = x, z, pref, net
        self.i = int(x["metadata_index"])
        self.src, self.ref = [x[k + "_points"].astype(float) for k in ["src", "ref"]]
        assert f.xyz_digest(x) == str(z[pref + "xyz"])
        self.plane = refinement.orientation(self.src, self.ref, np.eye(4))
        self.tree = cKDTree(self.ref)
        self.normal = surfaces._Normals(self.tree, self.ref)
        self.fit_cache = {}
        self.retry_cache = {}
        self.network = None

    def fit(self, fb, penalty):
        if penalty is None or len(self.ref) < 12 or len(self.src) < 40:
            return fb.copy()
        key = fb.tobytes(), penalty
        if key not in self.fit_cache:
            self.fit_cache[key] = surfaces.anchored_fit(
                self.tree,
                self.ref,
                self.normal,
                self.normal.confidence,
                self.src,
                fb,
                0.6,
                penalty,
                5,
            )
        return self.fit_cache[key].copy()

    def retry(self, plane, key, base):
        if self.net is None:
            raise NeedNetwork()
        if self.network is None:
            self.network = f.native_outputs(f.collate(self.x, self.net, 2), self.net[0])
            for j, k in enumerate(["native", "plain"]):
                np.testing.assert_array_equal(
                    f.pose(self.network[j]), self.z[self.pref + k]
                )
        if key == "self":
            key = "full"  # self-prior intervention is confined to the first pass
        if key not in self.retry_cache:
            alt, info = refinement.recover(
                self.network[int(key == "nofine")],
                self.net[0],
                f.variant(self.net[3], key),
                self.i,
                plane,
                self.src,
                self.ref,
                base,
            )
            self.retry_cache[key] = (alt, info)
        alt, info = self.retry_cache[key]
        if info["recovery"] == "none":
            return base, False
        switched = bool(refinement.verify_switch(self.src, self.ref, base, alt)[0])
        return (alt if switched else base), switched

    def run(self, key, penalty=0.05, flip=True, adjust=True):
        native = self.z[self.pref + ("plain" if key == "nofine" else "native")].astype(
            float
        )
        fb = self.z[self.pref + key].astype(float)
        base = self.fit(fb, penalty)
        plane = dict(
            self.plane, dot=float(self.plane["rv"] @ base[:3, :3] @ self.plane["sv"])
        )
        triggered = bool(refinement.flipped(plane))
        safe, switched = base, False
        fan = False
        if triggered:
            if flip:
                safe, switched = self.retry(plane, key, base)
            p = safe
        elif adjust and not self.pref:
            p, fan = refinement.adjust(
                self.src, self.ref, native, fb, base, plane, configuration()[0][0][0]
            )
        else:
            p = base
        return (
            p,
            dict(
                flip=triggered,
                switched=switched,
                fan=bool(fan),
                adjusted=bool(not np.array_equal(p, safe)),
            ),
            base,
            safe,
        )


class SparseReplay:
    """Same branches as r64.sparse.register, memoize the searches that depend only on the clouds."""

    def __init__(self, ds, i, x):
        a, b = [f.voxelize(v, 0.15) for v in refinement.raw_for(ds, i, x)]
        self.geo = sp.Support(a, b)
        self.evidence = sp.Evidence(self.geo)
        self.search = {}
        self.cache = {}

    def run(self, p0, p1):
        tag = p0.tobytes(), p1.tobytes()
        if tag not in self.cache:
            self.cache[tag] = self.single(p0, p1.copy())
        return self.cache[tag]

    def single(self, p0, p1):
        (_, (head, rule)), (learned, threshold, guard, plane) = configuration()[0]
        geo, evidence = self.geo, self.evidence
        p1[:3, 3] *= 0.5
        sc = np.stack([geo.describe(v) for v in (p0, p1)])[:, :6]
        prev = int(sp.decide(sc[None], sp.quality(sc, head)[None], rule)[0])
        win = 5 if prev else 0
        pose = geo.fit(p1) if prev else p0
        incumbent = evidence.one(pose)
        base_score = float(sp.score(sp.predict(incumbent[None], learned))[0])
        ordinary, relaxed, tol, _ = guard
        outside = tol is not None and bool(sp.bad(incumbent, tol))
        retry = outside or base_score < threshold
        grounded = bool(
            retry
            and plane is not None
            and (outside or not plane[2])
            and sp.flat(sp.shape(evidence), plane)
        )
        if retry:
            if grounded not in self.search:
                new = sp.constrained(evidence) if grounded else sp.search(geo)
                q = (
                    sp.score(
                        sp.predict(np.stack([evidence.one(p) for p in new]), learned)
                    )
                    if new
                    else None
                )
                self.search[grounded] = (new, q)
            new, q = self.search[grounded]
            if new:
                j = int(q.argmax())
                if q[j] > base_score + (relaxed if outside else ordinary):
                    return (
                        new[j],
                        ("floor" if grounded else "yaw") + str(j + 1),
                        bool(retry),
                        pose,
                    )
        return pose, sp.STEMS[win], bool(retry), pose
