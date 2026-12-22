"""HD-map review / correction tool (local web app).

run:  python3 hdmap.py review <recording>   (or: HDMAP_REC=<recording> python3 tool/server.py)
then open http://127.0.0.1:8765 (PORT changes the port).
Edits are saved to <output>/hdmap_edit.json (+ timestamped copies in <output>/history/).
"""
import io
import json
import os
import shutil
import sys
import time
from functools import lru_cache

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file, send_from_directory

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from camproj import PoseInterp  # noqa: E402
from common import (OUT, REC, cam_cfg, calib, camera_index, cams, lidar_index, main_cam,  # noqa: E402
                    map_cams, rig, scan_period)
import s2_ground_map as s2  # noqa: E402
from s6_export import export  # noqa: E402
from s7_qa import run_qa, summary  # noqa: E402

BEV = os.path.join(OUT, "bev")
AUTO = os.path.join(OUT, "hdmap_auto.json")
EDIT = os.path.join(OUT, "hdmap_edit.json")
HIST = os.path.join(OUT, "history")
TILE = 256
LEVELS = 7
CAMS = map_cams() + [c for c in cams() if c not in map_cams()]   # cameras that feed the map first
MAIN = main_cam()
if not os.path.exists(os.path.join(BEV, "grid.json")) or not os.path.exists(AUTO):
    sys.exit(f"no map in {OUT}. Build it first with:  python3 hdmap.py run {REC}")

app = Flask(__name__, static_folder=os.path.join(HERE, "static"))
G = json.load(open(os.path.join(BEV, "grid.json")))
print("loading rasters ...", flush=True)


def pyramid(img):
    lv = [img]
    for _ in range(LEVELS - 1):
        a = lv[-1]
        lv.append(cv2.resize(a, (max(a.shape[1] // 2, 1), max(a.shape[0] // 2, 1)), interpolation=cv2.INTER_AREA))
    return lv


def gray_u8(a, lo, hi, gamma=1.0):
    v = np.clip((np.nan_to_num(a.astype(np.float32), nan=lo) - lo) / (hi - lo), 0, 1) ** gamma
    return (v * 255).astype(np.uint8)


LAYERS = {}
_paint = np.load(os.path.join(BEV, "paint.npy"))
LAYERS["paint"] = pyramid(gray_u8(_paint, 0, 1, 0.8))
del _paint
_refl = np.load(os.path.join(BEV, "refl.npy"))
_obs = np.isfinite(_refl)
LAYERS["refl"] = pyramid(gray_u8(_refl, 0, 60, 0.6))
del _refl
if os.path.exists(os.path.join(BEV, "rgb.png")):   # camera orthophoto (absent for a LiDAR-only rig)
    _rgb = cv2.imread(os.path.join(BEV, "rgb.png"))
    LAYERS["rgb"] = pyramid(_rgb)
    del _rgb
GROUND = np.load(os.path.join(BEV, "ground_z.npy")).astype(np.float32)

# camera / pose machinery
POSES = s2.load_poses()
_off_f = os.path.join(OUT, "time_offsets.json")
OFFS = {k: v["offset_s"] for k, v in json.load(open(_off_f)).items()} if os.path.exists(_off_f) else {}
for _c in CAMS:  # cameras not used for the map: fixed offset from rig.json, else the main camera's
    OFFS.setdefault(_c, float(cam_cfg(_c).get("time_offset_s", OFFS.get(MAIN, -0.1))))
INTERP = {c: PoseInterp(POSES, OFFS[c]) for c in CAMS}
FILES = {f for c in CAMS for f in camera_index()[c][2]}   # the only images /img serves
WMAX = max([float(cam_cfg(c)["weight"]) for c in map_cams()] or [1.0])
HALF = scan_period() / 2
_, LROS, _ = lidar_index()
# keyframes: one per ~0.5 m of travel
KEYS, last = [], None
for k in range(len(POSES)):
    p = POSES[k][:3, 3]
    if last is None or np.linalg.norm(p - last) > 0.5:
        KEYS.append(k)
        last = p
KEYS = np.array(KEYS)
KEY_T = (LROS[KEYS] - LROS[0]) * 1e-9 + HALF
KEY_XY = POSES[KEYS][:, :2, 3]
print("ready:", len(KEYS), "keyframes", flush=True)


def ground_z(x, y):
    c = (x - G["x0"]) / G["res_z"] - 0.5
    r = (y - G["y0"]) / G["res_z"] - 0.5
    ci, ri = int(np.clip(c, 0, GROUND.shape[1] - 1)), int(np.clip(r, 0, GROUND.shape[0] - 1))
    z = GROUND[ri, ci]
    return float(z) if np.isfinite(z) else 0.0


def cam_frame(cam, key_i):
    """camera image nearest the keyframe time, with projection parameters."""
    idx, tns, files = camera_index()[cam]
    t_ns = int(LROS[0] + (KEY_T[key_i] - HALF) * 1e9) + int(HALF * 1e9)
    j = int(np.argmin(np.abs(tns - t_ns + int(OFFS.get(cam, -0.1) * 1e9))))
    T_ws = INTERP[cam](tns[j])
    c = calib()[cam]
    T = c["T_cam_lidar"] @ np.linalg.inv(T_ws)
    return dict(cam=cam, key=int(key_i), file=files[j], img=f"/img/{files[j]}", T=T.tolist(), K=c["K"].tolist(),
                D=c["D"].tolist(), W=c["W"], H=c["H"], t=float((tns[j] - LROS[0]) * 1e-9),
                ego=[float(T_ws[0, 3]), float(T_ws[1, 3]), float(np.arctan2(T_ws[1, 0], T_ws[0, 0]))])


def project(cam, T, pts):
    c = calib()[cam]
    P = np.asarray(pts, float) @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]
    z = P[:, 2]
    ok = z > 1.0
    x, y = P[:, 0] / np.maximum(z, 1e-6), P[:, 1] / np.maximum(z, 1e-6)
    r2 = x * x + y * y
    k1, k2, p1, p2, k3 = c["D"]
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    u = c["K"][0, 0] * xd + c["K"][0, 2]
    v = c["K"][1, 1] * yd + c["K"][1, 2]
    ok &= (u >= 0) & (u < c["W"]) & (v >= 0) & (v < c["H"]) & (r2 < 4) & (z / np.linalg.norm(P, axis=1) > 0.3)
    return u, v, z, ok


# ------------------------------------------------------------------ routes
@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/meta")
def meta():
    return jsonify(grid=G, tile=TILE, levels=LEVELS, layers=list(LAYERS), cams=CAMS, main_cam=MAIN,
                   name=rig()["name"],
                   keys=dict(n=len(KEYS), xy=np.round(KEY_XY[::2], 2).tolist(), t=np.round(KEY_T[::2], 2).tolist(), step=2),
                   ground=dict(x0=G["x0"], y0=G["y0"], res=G["res_z"], shape=list(GROUND.shape)),
                   edit_exists=os.path.exists(EDIT))


@app.route("/api/ground")
def ground():
    return Response(np.nan_to_num(GROUND, nan=0).astype("<f4").tobytes(), mimetype="application/octet-stream")


@lru_cache(maxsize=6000)
def tile_bytes(layer, z, tx, ty):
    img = LAYERS[layer][z]
    r0, c0 = ty * TILE, tx * TILE
    h, w = img.shape[:2]
    if r0 >= h or c0 >= w or r0 < 0 or c0 < 0:
        blk = np.zeros((TILE, TILE, 3) if img.ndim == 3 else (TILE, TILE), np.uint8)
    else:
        blk = img[r0:r0 + TILE, c0:c0 + TILE]
        if blk.shape[0] < TILE or blk.shape[1] < TILE:
            pad = np.zeros((TILE, TILE) + blk.shape[2:], np.uint8)
            pad[:blk.shape[0], :blk.shape[1]] = blk
            blk = pad
    blk = blk[::-1]   # north up
    ok, buf = cv2.imencode(".jpg" if layer == "rgb" else ".png", blk, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return buf.tobytes()


@app.route("/tile/<layer>/<int:z>/<int:tx>/<int:ty>")
def tile(layer, z, tx, ty):
    if layer not in LAYERS or not (0 <= z < LEVELS):
        return Response(status=404)
    b = tile_bytes(layer, z, tx, ty)
    return Response(b, mimetype="image/jpeg" if layer == "rgb" else "image/png",
                    headers={"Cache-Control": "max-age=86400"})


@app.route("/img/<path:f>")
def img(f):
    if f not in FILES:
        return Response(status=403)
    full = os.path.join(REC, f)
    return send_file(full, mimetype="image/png" if f.lower().endswith(".png") else "image/jpeg", max_age=86400)


@app.route("/api/map", methods=["GET"])
def get_map():
    src = request.args.get("src", "edit")
    f = EDIT if (src == "edit" and os.path.exists(EDIT)) else AUTO
    hd = json.load(open(f))
    hd["_source"] = os.path.basename(f)
    return jsonify(hd)


@app.route("/api/map", methods=["POST"])
def save_map():
    hd = request.get_json(force=True)
    hd.pop("_source", None)
    hd.setdefault("meta", {})["last_saved"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    os.makedirs(HIST, exist_ok=True)
    tmp = EDIT + ".tmp"
    json.dump(hd, open(tmp, "w"))
    os.replace(tmp, EDIT)
    shutil.copy(EDIT, os.path.join(HIST, f"hdmap_{time.strftime('%Y%m%d_%H%M%S')}.json"))
    return jsonify(ok=True, path=EDIT, saved=hd["meta"]["last_saved"])


@app.route("/api/qa", methods=["POST"])
def qa():
    hd = request.get_json(force=True)
    iss = run_qa(hd)
    return jsonify(issues=iss, summary=summary(iss))


@app.route("/api/refine", methods=["POST"])
def do_refine():
    """rebuild lanes / connectors / intersection outlines from the posted (edited) map; nothing is saved."""
    import s9_refine
    hd = request.get_json(force=True)
    hd, log = s9_refine.refine(hd, json.load(open(AUTO)), "browser map")
    return jsonify(map=hd, log=log)


@app.route("/api/export", methods=["POST"])
def do_export():
    hd = request.get_json(force=True)
    hd.pop("_source", None)
    f1, f2, counts = export(hd, os.path.join(OUT, "export"))
    return jsonify(ok=True, files=[f1, f2], counts=counts)


@app.route("/api/view")
def view():
    """best camera frame showing world point (x, y)."""
    x, y = float(request.args["x"]), float(request.args["y"])
    want = request.args.get("cam", "auto")
    z = ground_z(x, y)
    d = np.hypot(KEY_XY[:, 0] - x, KEY_XY[:, 1] - y)
    cand = np.argsort(d)[:400]
    best = None
    if not CAMS or (want != "auto" and want not in CAMS):
        return jsonify(ok=False)
    cams = (map_cams() or CAMS) if want == "auto" else [want]
    for ki in cand:
        if d[ki] > 35:
            break
        for cam in cams:
            c = calib()[cam]
            T_ws = POSES[KEYS[ki]]
            T = c["T_cam_lidar"] @ np.linalg.inv(T_ws)
            u, v, zc, ok = project(cam, T, [[x, y, z]])
            if not ok[0] or zc[0] < 3:
                continue
            # prefer 6-12 m away and near the image centre
            score = abs(zc[0] - 9) + 6 * abs(u[0] / c["W"] - 0.5) + 6 * abs(v[0] / c["H"] - 0.62)
            if want == "auto" and float(cam_cfg(cam)["weight"]) < WMAX:   # prefer the best-weighted cameras
                score += 1.5
            if best is None or score < best[0]:
                best = (score, cam, int(ki))
    if best is None:
        return jsonify(ok=False)
    return jsonify(ok=True, **cam_frame(best[1], best[2]))


@app.route("/api/frame")
def frame():
    cam = request.args.get("cam", MAIN)
    if cam not in CAMS:
        return jsonify(ok=False)
    k = int(np.clip(int(request.args.get("k", 0)), 0, len(KEYS) - 1))
    return jsonify(ok=True, **cam_frame(cam, k))


@app.route("/static/<path:f>")
def static_files(f):
    return send_from_directory(app.static_folder, f)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8765))
    app.run(host="127.0.0.1", port=port, threaded=True)
