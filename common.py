"""Access to one recording: rig description, LiDAR scans, camera frames and calibration.

The recording folder is given by HDMAP_REC (hdmap.py sets it from the command line; REC_DIR is the old
name). Without it, the folder that holds this code is used, as in the original layout. The sensors are
described by <recording>/rig.json (see docs/DATA_FORMAT.md); for recordings from the MiLa recorder
(meta.json + calibration/) the rig is derived automatically when rig.json is missing.

Results go to HDMAP_OUT, else <recording>/hdmap_labeling/output if it exists (old layout), else
<recording>/hdmap_output.
"""
import csv
import json
import os
from functools import lru_cache

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REC = os.path.abspath(os.environ.get("HDMAP_REC") or os.environ.get("REC_DIR") or os.path.dirname(HERE))


def _out_dir():
    if os.environ.get("HDMAP_OUT"):
        return os.path.abspath(os.environ["HDMAP_OUT"])
    old = os.path.join(REC, "hdmap_labeling", "output")
    return old if os.path.isdir(old) else os.path.join(REC, "hdmap_output")


OUT = _out_dir()


class RigError(Exception):
    pass


# ------------------------------------------------------------------ rig description
def _fold(s):
    return s.lower().replace(" ", "_").replace("-", "_")


def rig_from_recorder(rec):
    """Rig for a MiLa-recorder recording (meta.json + calibration/*.json), or None if it is not one."""
    mf = os.path.join(rec, "meta.json")
    ext_f = os.path.join(rec, "calibration", "all_cameras_extrinsics.json")
    int_f = os.path.join(rec, "calibration", "all_cameras_intrinsics.json")
    if not (os.path.exists(mf) and os.path.exists(ext_f) and os.path.exists(int_f)):
        return None
    meta = json.load(open(mf))
    intr = json.load(open(int_f))["cameras"]
    cams = []
    for c in meta.get("cameras", []):
        name = os.path.basename(c["folder"].rstrip("/"))
        key = None
        for k, v in intr.items():  # match by USB port first, then by name
            if c.get("port") and f"-usb-0:{c['port']}:" in v.get("device_by_path", ""):
                key = k
        if key is None:
            key = next((k for k in intr if _fold(k) in (name, _fold(c.get("role", "")))), None)
        cams.append(dict(name=name, index_name=c.get("role", name), calib=key))
    lid = meta.get("lidar", {})
    return dict(
        name=os.path.basename(os.path.normpath(rec)),
        lidar=dict(index="lidar.csv", rate_hz=20.0, deskew="ouster", intensity_field="reflectivity",
                   to_sensor_frame=lid.get("to_calibration_frame", np.eye(4).tolist())),
        camera_index="cameras.csv",
        calibration=dict(intrinsics="calibration/all_cameras_intrinsics.json",
                         extrinsics="calibration/all_cameras_extrinsics.json"),
        cameras=cams,
    )


def normalise_rig(r, rec):
    """Fill defaults and check the rig dict. Raises RigError with a readable message."""
    r = json.loads(json.dumps(r))
    r.setdefault("name", os.path.basename(os.path.normpath(rec)))
    L = r.setdefault("lidar", {})
    L.setdefault("index", "lidar.csv")
    L.setdefault("rate_hz", 10.0)
    L.setdefault("deskew", "none")
    L.setdefault("intensity_field", "intensity")
    L.setdefault("to_sensor_frame", np.eye(4).tolist())
    if L["deskew"] not in ("none", "ouster"):
        raise RigError(f"lidar.deskew must be 'none' or 'ouster', not {L['deskew']!r}")
    if np.asarray(L["to_sensor_frame"]).shape != (4, 4):
        raise RigError("lidar.to_sensor_frame must be a 4x4 matrix")
    r.setdefault("camera_index", "cameras.csv")
    r.setdefault("calibration", {})
    cams = r.setdefault("cameras", [])
    names = [c.get("name") for c in cams]
    if any(not n for n in names) or len(set(names)) != len(names):
        raise RigError("every camera needs a unique 'name'")
    for c in cams:
        c.setdefault("index_name", c["name"])
        c.setdefault("calib", c["name"])
        c.setdefault("use", True)
        c.setdefault("weight", 1.0)
        c.setdefault("ego_mask", [])
    used = [c for c in cams if c["use"]]
    mains = [c for c in cams if c.get("main")]
    if len(mains) > 1:
        raise RigError("only one camera can have \"main\": true")
    if used and not mains:  # default main camera: the first used camera with the largest weight
        max(used, key=lambda c: c["weight"])["main"] = True
    for c in cams:
        c["main"] = bool(c.get("main"))
    return r


@lru_cache(None)
def rig():
    f = os.path.join(REC, "rig.json")
    if os.path.exists(f):
        r = json.load(open(f))
    else:
        r = rig_from_recorder(REC)
        if r is None:
            raise RigError(f"{REC} has no rig.json. Create one with:  python3 hdmap.py init {REC}")
    return normalise_rig(r, REC)


def cams():
    """All camera names, in rig order."""
    return [c["name"] for c in rig()["cameras"]]


def map_cams():
    """Cameras that feed the map (use: true)."""
    return [c["name"] for c in rig()["cameras"] if c["use"]]


def main_cam():
    """Camera whose frames set the keyframes and the default view, or None without cameras."""
    return next((c["name"] for c in rig()["cameras"] if c["main"]), cams()[0] if cams() else None)


def cam_cfg(name):
    return next(c for c in rig()["cameras"] if c["name"] == name)


def rec_path(p):
    return p if os.path.isabs(p) else os.path.join(REC, p)


# ------------------------------------------------------------------ LiDAR
def scan_period():
    return 1.0 / float(rig()["lidar"]["rate_hz"])


def T_calib_from_pcd():
    """Raw point frame -> LiDAR sensor frame used everywhere (x forward, y left, z up)."""
    return np.array(rig()["lidar"]["to_sensor_frame"], dtype=np.float64)


_PCD_TYPES = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4",
              ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4"}


def read_pcd(path):
    """Structured array from a .pcd file (DATA binary or ascii)."""
    with open(path, "rb") as f:
        buf = f.read()
    k = buf.index(b"\nDATA ") + 1
    end = buf.index(b"\n", k) + 1
    head = {}
    for line in buf[:k].decode("ascii", "replace").splitlines():
        parts = line.split()
        if parts and not line.startswith("#"):
            head[parts[0].upper()] = parts[1:]
    mode = buf[k:end].split()[1].decode()
    counts = [int(c) for c in head.get("COUNT", ["1"] * len(head["FIELDS"]))]
    dt = []
    for name, size, typ, cnt in zip(head["FIELDS"], head["SIZE"], head["TYPE"], counts):
        t = _PCD_TYPES[(typ, int(size))]
        dt.append((name, t) if cnt == 1 else (name, t, (cnt,)))
    dt = np.dtype(dt)
    if mode == "binary":
        n = int(head["POINTS"][0])
        return np.frombuffer(buf[end:end + n * dt.itemsize], dtype=dt)
    if mode == "ascii":
        rows = np.loadtxt(buf[end:].decode().splitlines(), ndmin=2)
        return np.rec.fromarrays(rows.T[:len(dt.names)], dtype=dt)
    raise RigError(f"{path}: PCD 'DATA {mode}' is not supported; use binary or ascii")


def read_points(path):
    """Structured array with at least x, y, z from .pcd, KITTI .bin (x y z intensity float32) or .npy."""
    if path.endswith(".pcd"):
        return read_pcd(path)
    if path.endswith(".bin"):
        a = np.fromfile(path, dtype="<f4").reshape(-1, 4)
        return np.rec.fromarrays(a.T, names="x,y,z,intensity")
    if path.endswith(".npy"):
        a = np.load(path)
        if a.dtype.names:
            return a
        return np.rec.fromarrays(a[:, :4].T, names=["x", "y", "z", "intensity"][:min(a.shape[1], 4)])
    raise RigError(f"{path}: unknown point-cloud format (use .pcd, .bin or .npy)")


@lru_cache(None)
def _lidar_rows():
    L = rig()["lidar"]
    f = rec_path(L["index"])
    if not os.path.exists(f):
        raise RigError(f"LiDAR index {f} not found (see docs/DATA_FORMAT.md, or run hdmap.py init)")
    rows = list(csv.DictReader(open(f)))
    if not rows:
        raise RigError(f"{f} is empty")
    return rows


@lru_cache(None)
def lidar_index():
    """(scan index, stamp ns, wall time ns) arrays, one entry per scan."""
    rows = _lidar_rows()
    idx = np.array([int(r["index"]) for r in rows])
    ros = np.array([int(r.get("ros_stamp_ns") or r["stamp_ns"]) for r in rows], dtype=np.int64)
    wall = np.array([int(r.get("wall_time_ns") or r.get("ros_stamp_ns") or r["stamp_ns"]) for r in rows],
                    dtype=np.int64)
    return idx, ros, wall


@lru_cache(None)
def _scan_files():
    """File of each scan, by row of the LiDAR index (row k = pose k)."""
    return [r.get("file") or f"lidar/{int(r['index']):06d}.pcd" for r in _lidar_rows()]


def scan_xyz(k, with_attr=False):
    """Points of the k-th scan (row k of the LiDAR index, pose k) in the LiDAR sensor frame;
    with_attr also returns (reflectivity, intensity)."""
    a = read_points(rec_path(_scan_files()[int(k)]))
    p = np.stack([a["x"], a["y"], a["z"]], 1).astype(np.float64)
    T = T_calib_from_pcd()
    p = p @ T[:3, :3].T + T[:3, 3]
    if with_attr:
        names = a.dtype.names
        fld = rig()["lidar"]["intensity_field"]
        refl = a[fld].copy() if fld in names else np.zeros(len(a), np.float32)
        inten = a["intensity"].copy() if "intensity" in names else refl
        return p, refl, inten
    return p


def scan_times(p):
    """Per-point time within the scan (0..1) for motion compensation; 0.5 everywhere without deskew.
    'ouster': Ouster spins clockwise and column 0 points along -x of the sensor frame (+x of os_lidar)."""
    if rig()["lidar"]["deskew"] == "ouster":
        az_lidar = np.degrees(np.arctan2(-p[:, 1], -p[:, 0]))
        return np.mod(-az_lidar, 360.0) / 360.0
    return np.full(len(p), 0.5)


# ------------------------------------------------------------------ cameras
def _calib_files():
    C = rig()["calibration"]
    intr = json.load(open(rec_path(C["intrinsics"])))["cameras"] if C.get("intrinsics") else {}
    ext = json.load(open(rec_path(C["extrinsics"])))["cameras"] if C.get("extrinsics") else {}
    return intr, ext


@lru_cache(None)
def calib():
    """camera -> K, D (k1 k2 p1 p2 k3), W, H, T_cam_lidar (LiDAR sensor frame -> camera)."""
    intr, ext = _calib_files()
    out = {}
    for c in rig()["cameras"]:
        i = c if "K" in c else intr.get(c["calib"])
        e = c if "T_cam_lidar" in c else ext.get(c["calib"])
        if i is None or e is None:
            raise RigError(f"camera {c['name']}: no calibration (key {c['calib']!r}) in the calibration files")
        K = i.get("K", i.get("camera_matrix"))
        D = list(i.get("D", i.get("dist_coeffs", [0, 0, 0, 0, 0])))
        D = (D + [0.0] * 5)[:5]
        out[c["name"]] = dict(
            K=np.array(K, dtype=np.float64),
            D=np.array(D, dtype=np.float64),
            W=int(i.get("width", i.get("image_width"))),
            H=int(i.get("height", i.get("image_height"))),
            T_cam_lidar=np.array(e["T_cam_lidar"], dtype=np.float64),
        )
    return out


@lru_cache(None)
def camera_index():
    """cam -> (frame index array, time ns array, file list), sorted by time. Only cameras in the rig."""
    f = rec_path(rig()["camera_index"])
    by_index_name = {c["index_name"]: c["name"] for c in rig()["cameras"]}
    out = {c: ([], [], []) for c in cams()}
    if cams() and not os.path.exists(f):
        raise RigError(f"camera index {f} not found (see docs/DATA_FORMAT.md, or run hdmap.py init)")
    if cams():
        for n, r in enumerate(csv.DictReader(open(f))):
            c = by_index_name.get(r["camera"])
            if c is None:
                continue
            out[c][0].append(int(r.get("index") or n))
            out[c][1].append(int(r.get("wall_time_ns") or r["stamp_ns"]))
            out[c][2].append(r["file"])
    res = {}
    for c, (a, b, fl) in out.items():
        o = np.argsort(np.array(b, dtype=np.int64), kind="stable")
        res[c] = (np.array(a)[o], np.array(b, dtype=np.int64)[o], [fl[i] for i in o])
    return res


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
