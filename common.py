"""Shared loaders for the 20261125_125612 recording (7 cameras + Ouster OS1-128)."""
import csv
import json
import os
from functools import lru_cache

import numpy as np

# The recording is the folder that holds hdmap_labeling/, wherever it is; REC_DIR overrides it.
REC = os.environ.get("REC_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(REC, "hdmap_labeling", "output")

# camera folder name -> calibration key
CAM_KEY = {
    "front_mid": "front_wide",
    "front_narrow": "front_narrow",
    "front_left": "front_left",
    "front_right": "front_right",
    "back_left": "back_left",
    "back_right": "back_right",
    "back": "back",
}
CAMS = list(CAM_KEY)

PCD_DTYPE = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("i", "<u2"), ("r", "u1")])


def read_pcd(path):
    with open(path, "rb") as f:
        buf = f.read()
    k = buf.index(b"DATA binary\n") + len(b"DATA binary\n")
    return np.frombuffer(buf[k:], dtype=PCD_DTYPE)


@lru_cache(None)
def meta():
    return json.load(open(os.path.join(REC, "meta.json")))


@lru_cache(None)
def T_calib_from_pcd():
    """PCD (os_lidar) -> calibration frame (Ouster sensor frame, x fwd, y left, z up)."""
    return np.array(meta()["lidar"]["to_calibration_frame"], dtype=np.float64)


def scan_xyz(idx, with_attr=False):
    a = read_pcd(os.path.join(REC, "lidar", f"{idx:06d}.pcd"))
    p = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
    T = T_calib_from_pcd()
    p = p @ T[:3, :3].T + T[:3, 3]
    if with_attr:
        return p, a["r"].copy(), a["i"].copy()
    return p


@lru_cache(None)
def calib():
    ext = json.load(open(os.path.join(REC, "calibration", "all_cameras_extrinsics.json")))["cameras"]
    intr = json.load(open(os.path.join(REC, "calibration", "all_cameras_intrinsics.json")))["cameras"]
    out = {}
    for cam, key in CAM_KEY.items():
        e, i = ext[key], intr[key]
        out[cam] = dict(
            K=np.array(i["camera_matrix"], dtype=np.float64),
            D=np.array(i["dist_coeffs"], dtype=np.float64),
            W=int(i["image_width"]),
            H=int(i["image_height"]),
            T_cam_lidar=np.array(e["T_cam_lidar"], dtype=np.float64),
        )
    return out


@lru_cache(None)
def lidar_index():
    rows = list(csv.DictReader(open(os.path.join(REC, "lidar.csv"))))
    idx = np.array([int(r["index"]) for r in rows])
    ros = np.array([int(r["ros_stamp_ns"]) for r in rows], dtype=np.int64)
    wall = np.array([int(r["wall_time_ns"]) for r in rows], dtype=np.int64)
    return idx, ros, wall


@lru_cache(None)
def camera_index():
    """cam -> (frame_idx array, wall_time_ns array, file list)."""
    rows = list(csv.DictReader(open(os.path.join(REC, "cameras.csv"))))
    name_map = {"front narrow": "front_narrow", "front left": "front_left", "front mid": "front_mid",
                "front right": "front_right", "back left": "back_left", "back": "back", "back right": "back_right"}
    out = {}
    for r in rows:
        c = name_map[r["camera"]]
        out.setdefault(c, ([], [], []))
        out[c][0].append(int(r["index"]))
        out[c][1].append(int(r["wall_time_ns"]))
        out[c][2].append(r["file"])
    return {c: (np.array(a), np.array(b, dtype=np.int64), f) for c, (a, b, f) in out.items()}


def nearest_image(cam, wall_ns):
    idx, t, files = camera_index()[cam]
    j = int(np.clip(np.searchsorted(t, wall_ns), 1, len(t) - 1))
    if abs(t[j - 1] - wall_ns) < abs(t[j] - wall_ns):
        j -= 1
    return files[j], (t[j] - wall_ns) * 1e-9


def project(cam, pts_lidar):
    """Project Nx3 points in calibration (sensor) frame into camera `cam`.
    Returns uv (Nx2), depth (N), valid mask."""
    import cv2
    c = calib()[cam]
    T = c["T_cam_lidar"]
    pc = pts_lidar @ T[:3, :3].T + T[:3, 3]
    z = pc[:, 2]
    ok = z > 0.3
    uv = np.full((len(pc), 2), -1.0)
    if ok.any():
        u, _ = cv2.projectPoints(pc[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c["K"], c["D"])
        uv[ok] = u.reshape(-1, 2)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < c["W"]) & (uv[:, 1] >= 0) & (uv[:, 1] < c["H"])
    # reject points far outside the well-calibrated FOV (distortion model blows up)
    ray = pc / np.maximum(np.linalg.norm(pc, axis=1, keepdims=True), 1e-6)
    ok &= ray[:, 2] > 0.25
    return uv, z, ok
