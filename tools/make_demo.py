#!/usr/bin/env python3
"""Cut a small review-only demo out of a finished recording: one area of the map, its camera frames and the
part of the drive that passes it. The demo opens in the review tool without the LiDAR scans or the full
camera streams, so it is small enough to share.

  python3 tools/make_demo.py <recording> --center X Y [--size 200] [--out demo_intersection]

<recording> must have a built map (hdmap.py run). X Y are map coordinates in metres (the review tool shows
them under the cursor). Writes <out>/ (a recording folder with rig.json and hdmap_output/) and <out>.zip.
Camera frames are kept for every --step metres of the drive within --radius of the centre and scaled by
--scale (the calibration is scaled to match).
"""
import argparse
import csv
import json
import os
import shutil
import sys
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--center", nargs=2, type=float, required=True, metavar=("X", "Y"))
    ap.add_argument("--size", type=float, default=200.0, help="side of the square map area in metres")
    ap.add_argument("--radius", type=float, default=70.0, help="keep the drive within this distance of the centre")
    ap.add_argument("--step", type=float, default=1.0, help="metres of drive between kept camera frames")
    ap.add_argument("--scale", type=float, default=0.5, help="image scale")
    ap.add_argument("--quality", type=int, default=80, help="JPEG quality")
    ap.add_argument("--name", default="demo_intersection")
    ap.add_argument("--out", help="output folder (default ./<name>)")
    a = ap.parse_args()
    os.environ["HDMAP_REC"] = os.path.abspath(a.recording)
    sys.path.insert(0, HERE)
    import common
    from common import OUT, REC, calib, camera_index, cams, lidar_index, rig, scan_period

    dst = os.path.abspath(a.out or a.name)
    if os.path.exists(dst):
        sys.exit(f"{dst} exists; remove it first")
    dout = os.path.join(dst, "hdmap_output")
    os.makedirs(os.path.join(dout, "bev"))
    R = rig()
    cx, cy = a.center

    # ---- map rasters, cropped on the 0.5 m grid so every resolution stays aligned
    g = json.load(open(os.path.join(OUT, "bev", "grid.json")))
    half = a.size / 2
    x0 = g["x0"] + max(0.0, np.floor((cx - half - g["x0"]) / 0.5) * 0.5)
    y0 = g["y0"] + max(0.0, np.floor((cy - half - g["y0"]) / 0.5) * 0.5)
    x1 = min(g["x1"], x0 + a.size)
    y1 = min(g["y1"], y0 + a.size)
    ng = dict(g, x0=x0, y0=y0, x1=x1, y1=y1)
    for key, res in (("nz", g["res_z"]), ("nh", g["res_hi"]), ("nhh", g["res_h"])):
        ng[key] = [int(round((x1 - x0) / res)), int(round((y1 - y0) / res))]
    json.dump(ng, open(os.path.join(dout, "bev", "grid.json"), "w"), indent=1)

    def crop(arr, res):
        c0, r0 = int(round((x0 - g["x0"]) / res)), int(round((y0 - g["y0"]) / res))
        return arr[r0:r0 + int(round((y1 - y0) / res)), c0:c0 + int(round((x1 - x0) / res))]

    for f, res in (("paint.npy", g["res_hi"]), ("refl.npy", g["res_hi"]), ("ground_z.npy", g["res_z"]),
                   ("height.npy", g["res_h"])):   # height: refine needs the road-level surface
        np.save(os.path.join(dout, "bev", f), np.ascontiguousarray(crop(np.load(os.path.join(OUT, "bev", f)), res)))
    if os.path.exists(os.path.join(OUT, "bev", "rgb.png")):
        cv2.imwrite(os.path.join(dout, "bev", "rgb.png"), crop(cv2.imread(os.path.join(OUT, "bev", "rgb.png")),
                                                                g["res_hi"]))
    print(f"map area x {x0:.1f}..{x1:.1f}, y {y0:.1f}..{y1:.1f}")

    # ---- the part of the drive near the centre (first to last scan within --radius)
    P = dict(np.load(os.path.join(OUT, "poses.npz")))
    d = np.hypot(P["poses"][:, 0, 3] - cx, P["poses"][:, 1, 3] - cy)
    near = np.where(d < a.radius)[0]
    if not len(near):
        sys.exit("the drive never comes within --radius of --center")
    k0, k1 = int(near[0]), int(near[-1]) + 1
    np.savez(os.path.join(dout, "poses.npz"), **{k: (v[k0:k1] if v.ndim and len(v) == len(d) else v)
                                                 for k, v in P.items()})
    rows = list(csv.DictReader(open(common.rec_path(R["lidar"]["index"]))))[k0:k1]
    with open(os.path.join(dst, "lidar.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"drive: scans {k0}..{k1 - 1} ({(k1 - k0) * scan_period():.0f} s)")

    # ---- camera frames: the frame each camera shows at every --step metres of that drive
    offs = {k: v["offset_s"] for k, v in json.load(open(os.path.join(OUT, "time_offsets.json"))).items()}
    shutil.copy(os.path.join(OUT, "time_offsets.json"), dout)
    _, lros, _ = lidar_index()
    keys, last = [], None
    for k in range(k0, k1):
        p = P["poses"][k, :3, 3]
        if last is None or np.linalg.norm(p - last) > a.step:
            keys.append(k)
            last = p
    ci = camera_index()
    main = common.main_cam()
    cal_out, ext_out, img_rows, n_img = {}, {}, [], 0
    for cam in cams():
        idx, tns, files = ci[cam]
        off = offs.get(cam, offs.get(main, -0.1))
        # same choice as the review tool's cam_frame(): frame time = scan mid-time - camera offset
        t_want = [int(lros[k]) + int(scan_period() / 2 * 1e9) - int(off * 1e9) for k in keys]
        pick = sorted({int(np.argmin(np.abs(tns - t))) for t in t_want})
        for j in pick:
            im = cv2.imread(os.path.join(REC, files[j]))
            if im is None:
                continue
            im = cv2.resize(im, (int(round(im.shape[1] * a.scale)), int(round(im.shape[0] * a.scale))),
                            interpolation=cv2.INTER_AREA)
            out = os.path.join(dst, files[j])
            os.makedirs(os.path.dirname(out), exist_ok=True)
            cv2.imwrite(out, im, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
            img_rows.append([cam, int(idx[j]), int(tns[j]), files[j]])
            n_img += 1
        c = calib()[cam]
        s = a.scale
        K = c["K"].copy()
        K[0, 0] *= s
        K[1, 1] *= s
        K[0, 2] = s * (K[0, 2] + 0.5) - 0.5
        K[1, 2] = s * (K[1, 2] + 0.5) - 0.5
        cal_out[cam] = dict(camera_matrix=K.tolist(), dist_coeffs=c["D"].tolist(),
                            image_width=int(round(c["W"] * s)), image_height=int(round(c["H"] * s)))
        ext_out[cam] = dict(T_cam_lidar=c["T_cam_lidar"].tolist())
        print(f"  {cam}: {len(pick)} frames")
    with open(os.path.join(dst, "cameras.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "index", "wall_time_ns", "file"])
        w.writerows(sorted(img_rows, key=lambda r: (r[0], r[2])))
    os.makedirs(os.path.join(dst, "calibration"))
    json.dump(dict(cameras=cal_out), open(os.path.join(dst, "calibration", "intrinsics.json"), "w"), indent=1)
    json.dump(dict(cameras=ext_out), open(os.path.join(dst, "calibration", "extrinsics.json"), "w"), indent=1)

    # ---- the map: elements with a point inside the area; references to dropped elements removed
    def inside(pts):
        p = np.asarray(pts, float)[:, :2]
        return bool(((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)).any())

    def cut(hd):
        hd = json.loads(json.dumps(hd))
        hd["lane_lines"] = [e for e in hd["lane_lines"] if inside(e["points"])]
        hd["lanes"] = [e for e in hd["lanes"] if inside(e["centerline"])]
        hd["crosswalks"] = [e for e in hd["crosswalks"] if inside(e["edge1"] + e["edge2"])]
        hd["stop_lines"] = [e for e in hd["stop_lines"] if inside(e["points"])]
        hd["intersections"] = [e for e in hd["intersections"] if inside(e["polygon"])]
        lanes = {e["id"] for e in hd["lanes"]}
        xws = {e["id"] for e in hd["crosswalks"]}
        sls = {e["id"] for e in hd["stop_lines"]}
        ints = {e["id"] for e in hd["intersections"]}
        for e in hd["lanes"]:
            e["predecessors"] = [i for i in e["predecessors"] if i in lanes]
            e["successors"] = [i for i in e["successors"] if i in lanes]
            for k in ("left_neighbor_id", "right_neighbor_id"):
                if e.get(k) is not None and e[k] not in lanes:
                    e[k] = None
            if e.get("intersection_id") is not None and e["intersection_id"] not in ints:
                e["intersection_id"] = None
        for e in hd["intersections"]:
            e["lane_ids"] = [i for i in e["lane_ids"] if i in lanes]
            e["crosswalk_ids"] = [i for i in e.get("crosswalk_ids", []) if i in xws]
            e["stop_line_ids"] = [i for i in e.get("stop_line_ids", []) if i in sls]
            for leg in e.get("legs", []):
                leg["inbound"] = [i for i in leg["inbound"] if i in lanes]
                leg["outbound"] = [i for i in leg["outbound"] if i in lanes]
        hd["meta"]["recording"] = a.name
        hd["meta"]["demo"] = f"cut from {R['name']}: x {x0:.1f}..{x1:.1f}, y {y0:.1f}..{y1:.1f}"
        return hd

    for f in ("hdmap_auto.json", "hdmap_edit.json"):
        if os.path.exists(os.path.join(OUT, f)):
            hd = cut(json.load(open(os.path.join(OUT, f))))
            json.dump(hd, open(os.path.join(dout, f), "w"))
            print(f"  {f}: {len(hd['lanes'])} lanes, {len(hd['lane_lines'])} lines, "
                  f"{len(hd['crosswalks'])} crosswalks, {len(hd['intersections'])} intersections")

    # ---- rig.json
    rig_out = dict(
        name=a.name, review_only=True,
        notes=f"Review-only demo cut from recording {R['name']} by tools/make_demo.py: the map and camera frames "
              f"around ({cx:.0f}, {cy:.0f}). LiDAR scans are not included, so hdmap.py run cannot rebuild it.",
        lidar={k: v for k, v in R["lidar"].items() if k != "index"} | {"index": "lidar.csv"},
        camera_index="cameras.csv",
        calibration=dict(intrinsics="calibration/intrinsics.json", extrinsics="calibration/extrinsics.json"),
        cameras=[{k: v for k, v in c.items() if k in ("name", "use", "weight", "main", "time_offset_s")}
                 for c in R["cameras"]],
    )
    sys.path.insert(0, HERE)
    from hdmap import dump_json
    dump_json(rig_out, os.path.join(dst, "rig.json"))

    zp = dst + ".zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for root, _, fs in os.walk(dst):
            for fn in sorted(fs):
                full = os.path.join(root, fn)
                z.write(full, os.path.relpath(full, os.path.dirname(dst)))
    print(f"wrote {dst} ({n_img} images) and {zp} ({os.path.getsize(zp) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
