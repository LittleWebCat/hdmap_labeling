"""Reference line (smoothed ego path) and Frenet <-> world helpers."""
import json
import os
import sys

import numpy as np
from scipy import ndimage
from scipy.interpolate import splev, splprep

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402

BEV = os.path.join(OUT, "bev")


def grid():
    return json.load(open(os.path.join(BEV, "grid.json")))


class RefLine:
    def __init__(self, poses=None, ds=0.1, smooth=4.0, polyline=None):
        if polyline is not None:
            xy = np.asarray(polyline, float)[:, :2]
            seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            cs = np.r_[0, np.cumsum(seg)]
            tt = np.linspace(0, cs[-1], max(int(cs[-1] / 0.05), 2))
            pts = np.stack([np.interp(tt, cs, xy[:, 0]), np.interp(tt, cs, xy[:, 1])], 1)
            self.scan_idx = None
            self._finish(pts, ds)
            return
        xy = poses[:, :2, 3]
        keep = [0]
        for i in range(1, len(xy)):
            if np.linalg.norm(xy[i] - xy[keep[-1]]) > 0.3:
                keep.append(i)
        xy = xy[keep]
        self.scan_idx = np.array(keep)
        tck, u = splprep(xy.T, s=len(xy) * smooth * 0.01, k=3)
        uu = np.linspace(0, 1, 20000)
        pts = np.array(splev(uu, tck)).T
        self._finish(pts, ds)

    def _finish(self, pts, ds):
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        sc = np.r_[0, np.cumsum(seg)]
        self.L = sc[-1]
        self.s = np.arange(0, self.L, ds)
        self.xy = np.stack([np.interp(self.s, sc, pts[:, 0]), np.interp(self.s, sc, pts[:, 1])], 1)
        d = np.gradient(self.xy, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.t = d
        self.n = np.stack([-d[:, 1], d[:, 0]], 1)  # left normal
        self.heading = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        self.ds = ds
        # map scan index -> s (for camera lookups)
        from scipy.spatial import cKDTree
        self._tree = cKDTree(self.xy)

    def to_world(self, s, d):
        s = np.asarray(s, float)
        i = np.clip(s / self.ds, 0, len(self.s) - 1)
        x = np.interp(i, np.arange(len(self.s)), self.xy[:, 0])
        y = np.interp(i, np.arange(len(self.s)), self.xy[:, 1])
        nx = np.interp(i, np.arange(len(self.s)), self.n[:, 0])
        ny = np.interp(i, np.arange(len(self.s)), self.n[:, 1])
        return np.stack([x + d * nx, y + d * ny], -1)

    def to_frenet(self, xy):
        """approximate projection (nearest reference sample, refined along tangent)."""
        xy = np.atleast_2d(xy)
        _, j = self._tree.query(xy)
        r = xy - self.xy[j]
        ds = np.sum(r * self.t[j], 1)
        d = np.sum(r * self.n[j], 1)
        return self.s[j] + ds, d


def sample_strip(raster, g, res, ref, d_max=18.0, dd=0.05, order=1, cval=np.nan):
    """Sample a world raster (row=y, col=x) into an (S, D) Frenet strip."""
    dvals = np.arange(-d_max, d_max + 1e-9, dd)
    S = len(ref.s)
    out = np.empty((S, len(dvals)), np.float32)
    for a in range(0, S, 2000):
        b = min(a + 2000, S)
        X = ref.xy[a:b, None, 0] + dvals[None, :] * ref.n[a:b, None, 0]
        Y = ref.xy[a:b, None, 1] + dvals[None, :] * ref.n[a:b, None, 1]
        c = (X - g["x0"]) / res - 0.5
        r = (Y - g["y0"]) / res - 0.5
        out[a:b] = ndimage.map_coordinates(raster, [r.ravel(), c.ravel()], order=order, mode="constant",
                                           cval=cval).reshape(b - a, -1)
    return out, dvals
