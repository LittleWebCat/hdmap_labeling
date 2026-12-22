"""Step 3: camera -> BEV.  For keyframes every ~0.75 m, project the LiDAR road
surface cells (0.05 m) into every camera with "use": true in rig.json, sample
  * RGB colour            -> orthophoto (for review + yellow/white classification)
  * YOLOPv2 lane-line prob -> model lane evidence
  * YOLOPv2 drivable prob  -> model road evidence
with LiDAR-based occlusion rejection (cells behind cars/poles are skipped).
Also estimates the camera<->LiDAR time offset per camera first (skipped for a camera whose rig entry
gives "time_offset_s"). Without cameras this step does nothing and the map is built from LiDAR alone.

YOLOPv2 weights: HDMAP_YOLOP, else weights/yolopv2.pt next to this file, else ~/YOLOPv2/data/weights/yolopv2.pt
(download: https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt).
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
from camproj import DEV, PoseInterp, project_torch  # noqa: E402
from common import OUT, REC, cam_cfg, calib, camera_index, main_cam, map_cams, scan_period  # noqa: E402
import s2_ground_map as s2  # noqa: E402

BEV = os.path.join(OUT, "bev")


def find_yolop():
    """Path of the YOLOPv2 TorchScript weights, or None."""
    here = os.path.dirname(os.path.abspath(__file__))
    for p in (os.environ.get("HDMAP_YOLOP"), os.path.join(here, "weights", "yolopv2.pt"),
              os.path.expanduser("~/YOLOPv2/data/weights/yolopv2.pt")):
        if p and os.path.exists(p):
            return p
    return None

WIN = 22.0  # metres around the car


def load_grid():
    g = json.load(open(os.path.join(BEV, "grid.json")))
    refl_w = np.load(os.path.join(BEV, "refl_w.npy"))
    height = np.load(os.path.join(BEV, "height.npy"))
    gz = np.load(os.path.join(BEV, "ground_z.npy"))
    return g, refl_w, height, gz


def cell_z(g, height, gz, xs, ys):
    """z of BEV cells: 0.1 m height raster where observed, else 0.5 m ground surface."""
    hx = ((xs - g["x0"]) / g["res_h"]).astype(np.int64).clip(0, height.shape[1] - 1)
    hy = ((ys - g["y0"]) / g["res_h"]).astype(np.int64).clip(0, height.shape[0] - 1)
    z = height[hy, hx]
    fx = (xs - g["x0"]) / g["res_z"] - 0.5
    fy = (ys - g["y0"]) / g["res_z"] - 0.5
    zg = ndimage.map_coordinates(gz, [fy, fx], order=1, mode="nearest")
    return np.where(np.isfinite(z), z, zg)


class Yolop:
    def __init__(self):
        f = find_yolop()
        if f is None:
            sys.exit("YOLOPv2 weights not found. Download yolopv2.pt from "
                     "https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt into weights/, "
                     "or set HDMAP_YOLOP to its path.")
        self.dtype = torch.float16 if DEV == "cuda" else torch.float32  # half precision only on the GPU
        self.m = torch.jit.load(f, map_location=DEV).to(self.dtype).eval()

    @torch.no_grad()
    def __call__(self, bgr):
        H, W = bgr.shape[:2]
        nw = 640
        nh = int(round(H * nw / W))
        ph = (32 - nh % 32) % 32
        im = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        im = cv2.copyMakeBorder(im, ph // 2, ph - ph // 2, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x = torch.from_numpy(im[:, :, ::-1].copy()).to(DEV).permute(2, 0, 1)[None].to(self.dtype) / 255.0
        _, seg, ll = self.m(x)
        da = torch.softmax(seg.float(), 1)[:, 1:2]
        ll = ll.float()
        sl = slice(ph // 2, ph // 2 + nh)
        return ll[:, :, sl], da[:, :, sl]  # (1,1,nh,nw) at 640-wide scale


def sample(img_t, u, v, W, H):
    """bilinear sample (1,C,h,w) tensor at full-res pixel coords."""
    h, w = img_t.shape[-2:]
    gx = (u + 0.5) / W * 2 - 1
    gy = (v + 0.5) / H * 2 - 1
    grid = torch.stack([gx, gy], -1).view(1, 1, -1, 2).to(img_t.dtype)
    return F.grid_sample(img_t, grid, align_corners=False, mode="bilinear").view(img_t.shape[1], -1)


def estimate_offsets(poses, g, refl, height, gz):
    """Find camera time offset maximising correlation between LiDAR reflectivity
    of road cells and image brightness."""
    _, ros, _ = s2_lidar = __import__("common").lidar_index()
    P = PoseInterp(poses)
    speeds = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1) / scan_period()
    res = {}
    from scipy.spatial import cKDTree
    tr = poses[:, :2, 3]
    dense = np.concatenate([np.linspace(tr[i], tr[i + 1], 5, endpoint=False) for i in range(len(tr) - 1)])
    traj_tree = cKDTree(dense)
    for cam in map_cams():
        if "time_offset_s" in cam_cfg(cam):
            res[cam] = dict(offset_s=float(cam_cfg(cam)["time_offset_s"]), frames=0, score=[], fixed=True)
            print(cam, "offset", res[cam]["offset_s"], "(fixed in rig.json)", flush=True)
            continue
        idx, tns, files = camera_index()[cam]
        c = calib()[cam]
        cand = np.arange(-0.20, 0.201, 0.01)
        score = np.zeros(len(cand))
        frames = []
        for j in range(200, len(files) - 200, 37):
            tt = P.time_of(tns[j])
            k = int(np.clip(np.searchsorted(P.t, tt), 1, len(P.t) - 1))
            if speeds[min(k, len(speeds) - 1)] > 5:
                frames.append(j)
        frames = frames[:40]
        for j in frames:
            img = cv2.imread(os.path.join(REC, files[j]), cv2.IMREAD_GRAYSCALE)
            img_t = torch.from_numpy(img).to(DEV).float()[None, None]
            T = P(tns[j])
            cx, cy = T[0, 3], T[1, 3]
            x0 = int((cx - 15 - g["x0"]) / g["res_hi"])
            y0 = int((cy - 15 - g["y0"]) / g["res_hi"])
            sub = refl[max(y0, 0):y0 + 600, max(x0, 0):x0 + 600]
            yy, xx = np.nonzero(np.isfinite(sub))
            xs = g["x0"] + (xx + max(x0, 0) + 0.5) * g["res_hi"]
            ys = g["y0"] + (yy + max(y0, 0) + 0.5) * g["res_hi"]
            # on-road cells only (grass is bright in NIR LiDAR but dark in RGB)
            dtraj, _ = traj_tree.query(np.stack([xs, ys], 1))
            keep = dtraj < 5.0
            xs, ys, yy, xx = xs[keep], ys[keep], yy[keep], xx[keep]
            rv = sub[yy, xx]
            zs = cell_z(g, height, gz, xs, ys)
            X = torch.from_numpy(np.stack([xs, ys, zs], 1)).to(DEV)
            rv_t = torch.from_numpy(rv).to(DEV).double()
            for n, d in enumerate(cand):
                P.offset = d
                u, v, z, ok = project_torch(cam, X, P(tns[j]), min_depth=2.0)
                if ok.sum() < 500:
                    continue
                gv = sample(img_t, u[ok].float(), v[ok].float(), c["W"], c["H"])[0].double()
                r = rv_t[ok]
                score[n] += torch.corrcoef(torch.stack([gv, r]))[0, 1].item()
            P.offset = 0.0
        best = float(cand[np.argmax(score)])
        res[cam] = dict(offset_s=best, frames=len(frames), score=score.round(3).tolist())
        print(cam, "offset", best, "score", score.max().round(2), "at 0:", score[20].round(2), flush=True)
    json.dump(res, open(os.path.join(OUT, "time_offsets.json"), "w"), indent=1)
    return {k: v["offset_s"] for k, v in res.items()}


def main():
    t0 = time.time()
    USE_CAMS = map_cams()
    if not USE_CAMS:
        print("no cameras with \"use\": true in rig.json: skipping the camera step (LiDAR-only map)")
        for f in ("rgb.png", "ll_prob.npy", "da_prob.npy", "cam_w.npy"):
            if os.path.exists(os.path.join(BEV, f)):
                os.remove(os.path.join(BEV, f))
        return
    poses = s2.load_poses()
    g, refl_w, height, gz = load_grid()
    refl = np.load(os.path.join(BEV, "refl.npy"))
    offs_file = os.path.join(OUT, "time_offsets.json")
    if os.path.exists(offs_file):
        offs = {k: v["offset_s"] for k, v in json.load(open(offs_file)).items()}
    else:
        offs = estimate_offsets(poses, g, refl, height, gz)
    missing = [c for c in USE_CAMS if c not in offs]
    if missing:  # time_offsets.json from an earlier rig without these cameras
        offs = estimate_offsets(poses, g, refl, height, gz)
    print("offsets", offs, time.time() - t0, flush=True)
    masks = dict(np.load(os.path.join(OUT, "ego_masks.npz")))
    model = Yolop()
    nx, ny = g["nh"]
    N = nx * ny
    acc = {k: torch.zeros(N, device=DEV, dtype=torch.float32) for k in ["w", "r", "g", "b", "ll", "da", "llw"]}
    observed = np.isfinite(refl) & (refl_w > 0.02)
    interps = {cam: PoseInterp(poses, offs[cam]) for cam in USE_CAMS}
    # keyframes from the main camera's timestamps
    main = main_cam() if main_cam() in USE_CAMS else USE_CAMS[0]
    _, tmid, _ = camera_index()[main]
    Pm = interps[main]
    keys, last = [], None
    for j in range(len(tmid)):
        p = Pm(tmid[j])[:3, 3]
        if last is None or np.linalg.norm(p - last) > 0.75:
            keys.append(j)
            last = p
    print("keyframes", len(keys), flush=True)
    from common import lidar_index
    _, lros, _ = lidar_index()

    def load(job):
        cam, f = job
        return cv2.imread(os.path.join(REC, f))

    pool = ThreadPoolExecutor(12)
    jobs = []
    for j in keys:
        tj = tmid[j]
        row = []
        for cam in USE_CAMS:
            idx, tns, files = camera_index()[cam]
            m = int(np.argmin(np.abs(tns - tj)))
            row.append((cam, files[m], int(tns[m])))
        jobs.append(row)
    futs = [None] * len(jobs)
    for i in range(min(6, len(jobs))):
        futs[i] = [pool.submit(load, (c, f)) for c, f, _ in jobs[i]]
    for n, row in enumerate(jobs):
        if n + 6 < len(jobs):
            futs[n + 6] = [pool.submit(load, (c, f)) for c, f, _ in jobs[n + 6]]
        imgs = [f.result() for f in futs[n]]
        futs[n] = None
        T_ref = Pm(tmid[keys[n]])
        cx, cy = T_ref[0, 3], T_ref[1, 3]
        x0 = max(int((cx - WIN - g["x0"]) / g["res_hi"]), 0)
        y0 = max(int((cy - WIN - g["y0"]) / g["res_hi"]), 0)
        span = int(2 * WIN / g["res_hi"])
        sub = observed[y0:y0 + span, x0:x0 + span]
        yy, xx = np.nonzero(sub)
        if len(yy) == 0:
            continue
        xs = g["x0"] + (xx + x0 + 0.5) * g["res_hi"]
        ys = g["y0"] + (yy + y0 + 0.5) * g["res_hi"]
        zs = cell_z(g, height, gz, xs, ys)
        flat = torch.from_numpy((yy + y0).astype(np.int64) * nx + (xx + x0)).to(DEV)
        X = torch.from_numpy(np.stack([xs, ys, zs], 1)).to(DEV)
        # occlusion buffer from the nearest LiDAR scan (obstacle points only)
        k = int(np.argmin(np.abs(Pm.t - Pm.time_of(tmid[keys[n]]))))
        wpts, _, _ = s2.deskewed_world(k, poses)
        fx = (wpts[:, 0] - g["x0"]) / g["res_z"] - 0.5
        fy = (wpts[:, 1] - g["y0"]) / g["res_z"] - 0.5
        zg = ndimage.map_coordinates(gz, [fy, fx], order=1, mode="nearest")
        obs = wpts[(wpts[:, 2] - zg > 0.25) & (wpts[:, 2] - zg < 4.0)]
        Xo = torch.from_numpy(obs).to(DEV)
        for (cam, f, tns), img in zip(row, imgs):
            if img is None:
                continue
            c = calib()[cam]
            W, H = c["W"], c["H"]
            T = interps[cam](tns)
            u, v, z, ok = project_torch(cam, X, T, min_depth=1.5)
            if ok.sum() == 0:
                continue
            # occlusion: depth buffer at 1/8 res of obstacle points
            uo, vo, zo, oko = project_torch(cam, Xo, T, min_depth=0.5)
            s8 = 8
            bw, bh = W // s8 + 1, H // s8 + 1
            buf = torch.full((bh * bw,), 1e9, device=DEV, dtype=torch.float64)
            if oko.any():
                bi = (vo[oko] / s8).long() * bw + (uo[oko] / s8).long()
                buf.scatter_reduce_(0, bi, zo[oko], reduce="amin")
            buf = -F.max_pool2d(-buf.view(1, 1, bh, bw).float(), 5, 1, 2).view(-1).double()
            ci = (v / s8).long().clamp(0, bh - 1) * bw + (u / s8).long().clamp(0, bw - 1)
            ok &= z < buf[ci] + 0.3
            ui = u.long().clamp(0, W - 1)
            vi = v.long().clamp(0, H - 1)
            mk = torch.from_numpy(masks[cam]).to(DEV)
            ok &= ~mk[vi, ui]
            if ok.sum() == 0:
                continue
            uu, vv = u[ok].float(), v[ok].float()
            it = torch.from_numpy(img).to(DEV).permute(2, 0, 1)[None].float()
            col = sample(it, uu, vv, W, H)  # BGR
            ll, da = model(img)
            llv = sample(ll, uu, vv, W, H)[0]
            dav = sample(da, uu, vv, W, H)[0]
            d = torch.hypot(X[ok, 0] - T[0, 3], X[ok, 1] - T[1, 3]).float()
            w = 1.0 / (1.0 + (d / 7.0) ** 2)
            # per-camera weight from rig.json (e.g. lower for rolling-shutter side cameras)
            w = w * float(cam_cfg(cam)["weight"])
            fi = flat[ok]
            acc["w"].index_add_(0, fi, w)
            acc["b"].index_add_(0, fi, w * col[0])
            acc["g"].index_add_(0, fi, w * col[1])
            acc["r"].index_add_(0, fi, w * col[2])
            acc["ll"].index_add_(0, fi, w * llv)
            acc["da"].index_add_(0, fi, w * dav)
        if n % 100 == 0:
            print(f"key {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    W_ = acc["w"].clamp_min(1e-6)
    rgb = torch.stack([acc["r"], acc["g"], acc["b"]], -1) / W_[:, None]
    has = acc["w"] > 1e-3
    rgb[~has] = 0
    rgb = rgb.clamp(0, 255).byte().cpu().numpy().reshape(ny, nx, 3)
    ll = (acc["ll"] / W_).cpu().numpy().reshape(ny, nx)
    da = (acc["da"] / W_).cpu().numpy().reshape(ny, nx)
    wcam = acc["w"].cpu().numpy().reshape(ny, nx)
    ll[~has.cpu().numpy().reshape(ny, nx)] = np.nan
    da[~has.cpu().numpy().reshape(ny, nx)] = np.nan
    cv2.imwrite(os.path.join(BEV, "rgb.png"), rgb[:, :, ::-1])
    np.save(os.path.join(BEV, "ll_prob.npy"), ll.astype(np.float16))
    np.save(os.path.join(BEV, "da_prob.npy"), da.astype(np.float16))
    np.save(os.path.join(BEV, "cam_w.npy"), wcam.astype(np.float16))
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
