"""Step 2: deskew every scan with the odometry poses, find the road surface and
accumulate a high-resolution BEV of LiDAR reflectivity + ground height.

Outputs (output/bev/):
  grid.json            raster geometry (origin, resolution, shape)
  ground_z.npy         0.5 m ground height surface (float32, NaN = unknown)
  refl.npy             0.05 m range-weighted mean reflectivity of ground points (float32)
  refl_w.npy           accumulated weight (float32) -> observation confidence
  height.npy           0.10 m mean ground height (for curb detection)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT, scan_xyz  # noqa: E402
from s1_odometry import scan_times  # noqa: E402

BEV = os.path.join(OUT, "bev")
RES_HI = 0.05
RES_Z = 0.5
RES_H = 0.10
MAX_R_GROUND = 40.0
MAX_R_REFL = 22.0

_G = {}


def load_poses():
    f = os.path.join(OUT, "poses.npz")
    if not os.path.exists(f):
        f = os.path.join(OUT, "poses_kiss.npz")
    d = np.load(f)
    return d["poses"]


def deskewed_world(k, poses):
    p, refl, _ = scan_xyz(k, True)
    rng = np.hypot(p[:, 0], p[:, 1])
    keep = rng > 2.5
    p, refl, rng = p[keep], refl[keep], rng[keep]
    s = scan_times(p) - 0.5
    kk = min(max(k, 1), len(poses) - 1)
    D = np.linalg.inv(poses[kk - 1]) @ poses[kk]
    rv = Rotation.from_matrix(D[:3, :3]).as_rotvec()
    R = Rotation.from_rotvec(s[:, None] * rv[None]).as_matrix()
    q = np.einsum("nij,nj->ni", R, p) + s[:, None] * D[:3, 3][None]
    T = poses[k]
    w = q @ T[:3, :3].T + T[:3, 3]
    return w, refl, rng


def init(poses, grid):
    _G["poses"] = poses
    _G["grid"] = grid


def work_minz(k):
    poses, g = _G["poses"], _G["grid"]
    w, refl, rng = deskewed_world(k, poses)
    m = rng < MAX_R_GROUND
    w = w[m]
    ix = ((w[:, 0] - g["x0"]) / RES_Z).astype(np.int64)
    iy = ((w[:, 1] - g["y0"]) / RES_Z).astype(np.int64)
    nz_x, nz_y = g["nz"]
    ok = (ix >= 0) & (ix < nz_x) & (iy >= 0) & (iy < nz_y)
    flat = iy[ok] * nz_x + ix[ok]
    z = w[ok, 2]
    order = np.lexsort((z, flat))
    flat, z = flat[order], z[order]
    first = np.r_[True, flat[1:] != flat[:-1]]
    # second-lowest is more robust to single noise points below the road
    idx_first = np.flatnonzero(first)
    nxt = np.minimum(idx_first + 1, len(z) - 1)
    same = flat[nxt] == flat[idx_first]
    zz = np.where(same, z[nxt], z[idx_first])
    return flat[idx_first].astype(np.int64), zz.astype(np.float32)


def work_ground(k):
    poses, g = _G["poses"], _G["grid"]
    w, refl, rng = deskewed_world(k, poses)
    m = rng < MAX_R_GROUND
    w, refl, rng = w[m], refl[m], rng[m]
    gz = g["ground_z"]
    fx = (w[:, 0] - g["x0"]) / RES_Z - 0.5
    fy = (w[:, 1] - g["y0"]) / RES_Z - 0.5
    zg = ndimage.map_coordinates(gz, [fy, fx], order=1, mode="nearest", cval=np.nan)
    dz = w[:, 2] - zg
    ground = np.isfinite(dz) & (dz > -0.12) & (dz < 0.12)
    out = {}
    # high-res reflectivity
    gm = ground & (rng < MAX_R_REFL)
    ix = ((w[gm, 0] - g["x0"]) / RES_HI).astype(np.int64)
    iy = ((w[gm, 1] - g["y0"]) / RES_HI).astype(np.int64)
    nx, ny = g["nh"]
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    wt = 1.0 / (1.0 + (rng[gm][ok] / 8.0) ** 2)
    out["hi"] = ((iy[ok] * nx + ix[ok]).astype(np.int64), refl[gm][ok].astype(np.float32), wt.astype(np.float32))
    # height raster incl. curb tops / sidewalks: points within 0.35 m of local ground
    hm = np.isfinite(dz) & (dz > -0.15) & (dz < 0.35) & (rng < 30)
    ix = ((w[hm, 0] - g["x0"]) / RES_H).astype(np.int64)
    iy = ((w[hm, 1] - g["y0"]) / RES_H).astype(np.int64)
    nx2, ny2 = g["nhh"]
    ok = (ix >= 0) & (ix < nx2) & (iy >= 0) & (iy < ny2)
    out["h"] = ((iy[ok] * nx2 + ix[ok]).astype(np.int64), w[hm, 2][ok].astype(np.float32))
    # obstacle points (0.35 .. 2.5 m above ground) -> occupancy for curbs / poles / walls
    om = np.isfinite(dz) & (dz >= 0.35) & (dz < 2.5) & (rng < 30)
    ix = ((w[om, 0] - g["x0"]) / RES_H).astype(np.int64)
    iy = ((w[om, 1] - g["y0"]) / RES_H).astype(np.int64)
    ok = (ix >= 0) & (ix < nx2) & (iy >= 0) & (iy < ny2)
    out["o"] = (iy[ok] * nx2 + ix[ok]).astype(np.int64)
    return out


def select_scans(poses, step=0.15):
    keep, last = [], None
    for k in range(1, len(poses)):
        p = poses[k][:3, 3]
        if last is None or np.linalg.norm(p - last) >= step:
            keep.append(k)
            last = p
    return keep


def main():
    os.makedirs(BEV, exist_ok=True)
    poses = load_poses()
    traj = poses[:, :3, 3]
    pad = 40.0
    x0, y0 = np.floor(traj[:, 0].min() - pad), np.floor(traj[:, 1].min() - pad)
    x1, y1 = np.ceil(traj[:, 0].max() + pad), np.ceil(traj[:, 1].max() + pad)
    grid = dict(x0=float(x0), y0=float(y0), x1=float(x1), y1=float(y1))
    grid["nz"] = (int((x1 - x0) / RES_Z), int((y1 - y0) / RES_Z))
    grid["nh"] = (int((x1 - x0) / RES_HI), int((y1 - y0) / RES_HI))
    grid["nhh"] = (int((x1 - x0) / RES_H), int((y1 - y0) / RES_H))
    scans = select_scans(poses)
    print("scans used", len(scans), "grid", grid, flush=True)
    t0 = time.time()

    # ---- pass A: ground surface from per-scan low points
    nzx, nzy = grid["nz"]
    zsum = np.zeros(nzx * nzy)
    zcnt = np.zeros(nzx * nzy)
    zmin = np.full(nzx * nzy, np.inf)
    with Pool(24, initializer=init, initargs=(poses, grid)) as pool:
        for flat, z in pool.imap_unordered(work_minz, scans[::2], chunksize=8):
            zsum += np.bincount(flat, z, minlength=len(zsum))
            zcnt += np.bincount(flat, minlength=len(zsum))
            np.minimum.at(zmin, flat, z)
    print("pass A", time.time() - t0, flush=True)
    zmean = np.where(zcnt > 0, zsum / np.maximum(zcnt, 1), np.nan).reshape(nzy, nzx)
    # robust surface: per-scan minima are biased up where cars/walls hide the road.
    # take the lower envelope locally then reject outliers vs. a median surface.
    z = zmean.copy()
    for _ in range(3):
        filled = np.where(np.isfinite(z), z, np.nanmedian(z))
        med = ndimage.median_filter(filled, size=9)
        lowq = ndimage.percentile_filter(filled, 20, size=7)
        bad = ~np.isfinite(z) | (z - lowq > 0.15) | (np.abs(z - med) > 0.4)
        z = np.where(bad, np.nan, z)
    # fill holes by normalized convolution
    valid = np.isfinite(z).astype(np.float64)
    zf = np.where(np.isfinite(z), z, 0.0)
    for sig in (1.5, 4, 10):
        num = ndimage.gaussian_filter(zf * valid, sig)
        den = ndimage.gaussian_filter(valid, sig)
        fill = num / np.maximum(den, 1e-9)
        zf = np.where(valid > 0, zf, np.where(den > 1e-3, fill, zf))
        valid = np.maximum(valid, (den > 1e-3).astype(np.float64))
    ground_z = ndimage.gaussian_filter(zf, 0.8).astype(np.float32)
    ground_z[valid == 0] = np.nan
    grid["ground_z"] = ground_z

    # ---- pass B: ground points -> reflectivity / height / obstacles
    nx, ny = grid["nh"]
    rsum = np.zeros(nx * ny, np.float64)
    wsum = np.zeros(nx * ny, np.float64)
    nx2, ny2 = grid["nhh"]
    hsum = np.zeros(nx2 * ny2)
    hcnt = np.zeros(nx2 * ny2)
    ocnt = np.zeros(nx2 * ny2)
    with Pool(24, initializer=init, initargs=(poses, grid)) as pool:
        for n, out in enumerate(pool.imap_unordered(work_ground, scans, chunksize=8)):
            flat, r, w = out["hi"]
            rsum += np.bincount(flat, r * w, minlength=len(rsum))
            wsum += np.bincount(flat, w, minlength=len(wsum))
            flat, hz = out["h"]
            hsum += np.bincount(flat, hz, minlength=len(hsum))
            hcnt += np.bincount(flat, minlength=len(hsum))
            ocnt += np.bincount(out["o"], minlength=len(ocnt))
            if n % 500 == 0:
                print("pass B", n, len(scans), time.time() - t0, flush=True)
    refl = np.where(wsum > 0, rsum / np.maximum(wsum, 1e-9), np.nan).astype(np.float32).reshape(ny, nx)
    height = np.where(hcnt > 0, hsum / np.maximum(hcnt, 1), np.nan).astype(np.float32).reshape(ny2, nx2)
    np.save(os.path.join(BEV, "ground_z.npy"), ground_z)
    np.save(os.path.join(BEV, "refl.npy"), refl)
    np.save(os.path.join(BEV, "refl_w.npy"), wsum.astype(np.float32).reshape(ny, nx))
    np.save(os.path.join(BEV, "height.npy"), height)
    np.save(os.path.join(BEV, "obstacle_count.npy"), ocnt.astype(np.float32).reshape(ny2, nx2))
    meta = {k: v for k, v in grid.items() if k != "ground_z"}
    meta.update(res_hi=RES_HI, res_z=RES_Z, res_h=RES_H,
                convention="row 0 = y0 (south/min y), col 0 = x0; cell (r,c) centre = (x0+(c+.5)*res, y0+(r+.5)*res)",
                frame="odometry world = sensor frame of first scan (x fwd, y left, z up)")
    json.dump(meta, open(os.path.join(BEV, "grid.json"), "w"), indent=1)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
