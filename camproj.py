"""GPU helpers: pose interpolation at image time and BEV-cell -> image projection."""
import os
import sys

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT, calib, lidar_index, scan_period  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class PoseInterp:
    """T_world_sensor at an arbitrary host time (ns). Scan pose time = stamp + half a scan period."""

    def __init__(self, poses, offset_s=0.0):
        _, ros, _ = lidar_index()
        self.t = (ros - ros[0]).astype(np.float64) * 1e-9 + scan_period() / 2
        self.t0_ns = int(ros[0])
        self.P = poses
        self.slerp = Slerp(self.t, Rotation.from_matrix(poses[:, :3, :3]))
        self.offset = offset_s

    def time_of(self, ns):
        return (ns - self.t0_ns) * 1e-9 + self.offset

    def __call__(self, ns):
        t = np.clip(self.time_of(ns), self.t[0], self.t[-1])
        T = np.eye(4)
        T[:3, :3] = self.slerp([t]).as_matrix()[0]
        T[:3, 3] = [np.interp(t, self.t, self.P[:, i, 3]) for i in range(3)]
        return T


def ego_masks():
    f = os.path.join(OUT, "ego_masks.npz")
    if os.path.exists(f):
        return dict(np.load(f))
    return {}


def project_torch(cam, Xw, T_world_sensor, min_depth=1.0):
    """Xw: (N,3) torch float64/32 on DEV world points. Returns u, v, depth, valid (torch)."""
    c = calib()[cam]
    T = c["T_cam_lidar"] @ np.linalg.inv(T_world_sensor)
    R = torch.as_tensor(T[:3, :3], device=DEV, dtype=Xw.dtype)
    t = torch.as_tensor(T[:3, 3], device=DEV, dtype=Xw.dtype)
    Pc = Xw @ R.T + t
    z = Pc[:, 2]
    rn = torch.linalg.norm(Pc, dim=1).clamp_min(1e-6)
    valid = (z > min_depth) & (z / rn > 0.3)
    x = Pc[:, 0] / z.clamp_min(1e-6)
    y = Pc[:, 1] / z.clamp_min(1e-6)
    k1, k2, p1, p2, k3 = [float(v) for v in c["D"]]
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    K = c["K"]
    u = K[0, 0] * xd + K[0, 2]
    v = K[1, 1] * yd + K[1, 2]
    valid &= (u >= 0) & (u <= c["W"] - 1) & (v >= 0) & (v <= c["H"] - 1) & (r2 < 4.0)
    return u, v, z, valid
