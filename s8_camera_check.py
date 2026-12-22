"""Step 8: project the labelled map into camera images (visual verification).

usage: python s8_camera_check.py [hdmap.json]
writes output/camera_check/*.jpg  (one sheet per check location, the 3 best views from the rig's cameras)
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from camproj import PoseInterp  # noqa: E402
from common import OUT, REC, calib, camera_index, main_cam, map_cams  # noqa: E402
import s2_ground_map as s2  # noqa: E402

COL = {"CURB": (80, 80, 255), "VIRTUAL_EDGE": (80, 80, 200), "PARKING_EDGE": (255, 128, 255), "NONE": (160, 160, 160)}


def colour(m):
    if m in COL:
        return COL[m]
    if "YELLOW" in m:
        return (0, 215, 255)
    return (255, 255, 255)


def densify(p, step=0.4):
    p = np.asarray(p, float)
    out = [p[0]]
    for a, b in zip(p[:-1], p[1:]):
        n = max(int(np.linalg.norm(b[:2] - a[:2]) / step), 1)
        for t in np.linspace(0, 1, n + 1)[1:]:
            out.append(a + t * (b - a))
    return np.array(out)


def proj(cam, T, pts):
    c = calib()[cam]
    P = pts @ T[:3, :3].T + T[:3, 3]
    z = P[:, 2]
    ok = (z > 1.0) & (z / np.linalg.norm(P, axis=1) > 0.3)
    x, y = P[:, 0] / np.maximum(z, 1e-6), P[:, 1] / np.maximum(z, 1e-6)
    r2 = x * x + y * y
    ok &= r2 < 4
    uv, _ = cv2.projectPoints(np.c_[x, y, np.ones_like(x)].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), c["K"], c["D"])
    uv = uv.reshape(-1, 2)
    ok &= (uv[:, 0] > -50) & (uv[:, 0] < c["W"] + 50) & (uv[:, 1] > -50) & (uv[:, 1] < c["H"] + 50)
    return uv, ok


def draw_poly(img, cam, T, pts, col, w, closed=False):
    p = np.asarray(pts, float)
    if closed:
        p = np.vstack([p, p[:1]])
    d = densify(p)
    uv, ok = proj(cam, T, d)
    for i in range(len(d) - 1):
        if ok[i] and ok[i + 1]:
            cv2.line(img, tuple(int(v) for v in uv[i]), tuple(int(v) for v in uv[i + 1]), col, w, cv2.LINE_AA)


def overlay(hd, cam, j, P):
    idx, tns, files = camera_index()[cam]
    img = cv2.imread(os.path.join(REC, files[j]))
    T_ws = P(tns[j])
    T = calib()[cam]["T_cam_lidar"] @ np.linalg.inv(T_ws)
    s = 2 if img.shape[1] > 1100 else 1
    w = 2 * s
    for l in hd["lanes"]:
        draw_poly(img, cam, T, l["centerline"], (120, 255, 120) if not l["is_intersection"] else (220, 140, 220), s)
    for ln in hd["lane_lines"]:
        draw_poly(img, cam, T, ln["points"], colour(ln["mark_type"]), w)
    for x in hd["crosswalks"]:
        draw_poly(img, cam, T, [x["edge1"][0], x["edge1"][1], x["edge2"][1], x["edge2"][0]], (255, 0, 255), w, True)
    for sl in hd["stop_lines"]:
        draw_poly(img, cam, T, sl["points"], (0, 0, 255), 3 * s)
    for it in hd["intersections"]:
        draw_poly(img, cam, T, it["polygon"], (255, 180, 60), s, True)
    return img, files[j]


def best_frames(x, y, P, n=3):
    """frames where (x, y) is 6-14 m in front of a camera."""
    out = []
    for cam in map_cams():
        idx, tns, files = camera_index()[cam]
        c = calib()[cam]
        best = None
        for j in range(0, len(files), 6):
            T = c["T_cam_lidar"] @ np.linalg.inv(P(tns[j]))
            q = T[:3, :3] @ np.array([x, y, P(tns[j])[2, 3] - 2.0]) + T[:3, 3]
            if q[2] < 5 or q[2] > 16:
                continue
            u = q[0] / q[2]
            sc = abs(q[2] - 9) + 8 * abs(u)
            if best is None or sc < best[0]:
                best = (sc, j)
        if best:
            out.append((best[0], cam, best[1]))
    out.sort()
    return [(c, j) for _, c, j in out[:n]]


def main():
    f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "hdmap_auto.json")
    hd = json.load(open(f))
    if not map_cams():
        print("no cameras: nothing to check")
        return
    poses = s2.load_poses()
    offs = {k: v["offset_s"] for k, v in json.load(open(os.path.join(OUT, "time_offsets.json"))).items()}
    PI = {c: PoseInterp(poses, offs.get(c, -0.1)) for c in map_cams()}
    ref = main_cam() if main_cam() in PI else map_cams()[0]
    od = os.path.join(OUT, "camera_check")
    os.makedirs(od, exist_ok=True)
    spots = [(f"intersection{it['id']}", np.mean(np.array(it["polygon"])[:, :2], 0)) for it in hd["intersections"]]
    # mid-block spots along long lanes
    for l in hd["lanes"]:
        if not l["is_intersection"] and l["road"] == "route" and len(l["centerline"]) > 80 and len(spots) < 14:
            spots.append((f"lane{l['id']}", np.array(l["centerline"][len(l["centerline"]) // 2])[:2]))
    for name, (x, y) in spots:
        tiles = []
        for cam, j in best_frames(x, y, PI[ref]):
            img, fn = overlay(hd, cam, j, PI[cam])
            img = cv2.resize(img, (800, int(800 * img.shape[0] / img.shape[1])))
            cv2.putText(img, f"{cam} {os.path.basename(fn)}", (8, 24), 0, 0.7, (0, 255, 255), 2)
            img = cv2.copyMakeBorder(img, 0, 600 - img.shape[0], 0, 0, cv2.BORDER_CONSTANT) if img.shape[0] < 600 else img[:600]
            tiles.append(img)
        if tiles:
            cv2.imwrite(os.path.join(od, f"{name}.jpg"), np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])
            print("wrote", name, len(tiles))


if __name__ == "__main__":
    main()
