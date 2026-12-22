"""Export the current HD map as 3D line geometry for a LiDAR viewer.

Writes output/export/hdmap3d_<saved time>/:
  hdmap3d.json      every element as a 3D polyline / polygon with a layer name and RGB colour (map frame)
  hdmap3d.ply       the same lines as a PLY line set (vertices + coloured edges; Open3D read_line_set, CloudCompare, ...)
  poses.csv         per LiDAR scan: index, ros_stamp_ns, wall_time_ns, T_map_from_calib (4x4, row-major)
  hdmap_overlay.py  loader: puts the map into the frame of any scan / timestamp (numpy only; Open3D optional)
  log_map_archive_*.json, extras_*.json   the Argoverse 2 export of the same version
  README.md

Usage:  python3 s10_export_3d.py [map.json]      (default output/hdmap_edit.json)
"""
import csv
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import OUT, T_calib_from_pcd  # noqa: E402

RGB = {
    "SOLID_WHITE": (240, 240, 240), "DASHED_WHITE": (200, 200, 200), "DOUBLE_SOLID_WHITE": (240, 240, 240),
    "DOUBLE_DASH_WHITE": (200, 200, 200), "SOLID_YELLOW": (255, 200, 0), "DASHED_YELLOW": (230, 180, 0),
    "DOUBLE_SOLID_YELLOW": (255, 200, 0), "DOUBLE_DASH_YELLOW": (230, 180, 0),
    "CURB": (230, 60, 60), "VIRTUAL_EDGE": (130, 130, 130), "PARKING_EDGE": (240, 130, 200), "NONE": (130, 130, 130),
}
LAYER_RGB = {"centerline": (80, 200, 80), "centerline_opposite": (230, 140, 40), "connector": (200, 80, 220),
             "lane_boundary": (110, 110, 150), "crosswalk": (255, 0, 255), "stop_line": (255, 0, 0),
             "intersection": (0, 220, 220)}


def r3(P):
    return [[round(float(v), 3) for v in p[:3]] for p in P]


def build_layers(hd):
    L = {k: [] for k in ("lane_line", "curb", "parking_edge", "lane_centerline", "lane_boundary",
                         "crosswalk", "stop_line", "intersection")}
    for ln in hd["lane_lines"]:
        layer = {"curb": "curb", "parking": "parking_edge"}.get(ln["kind"], "lane_line")
        L[layer].append(dict(id=ln["id"], kind=ln["kind"], mark_type=ln["mark_type"], closed=False,
                             color=RGB.get(ln["mark_type"], (200, 200, 200)), points=r3(ln["points"])))
    for l in hd["lanes"]:
        if l["is_intersection"]:
            col = LAYER_RGB["connector"]
        elif l.get("direction") in ("with_route", "outbound_arm", "manual") or str(l.get("direction")).startswith("turn"):
            col = LAYER_RGB["centerline"]
        else:
            col = LAYER_RGB["centerline_opposite"]
        L["lane_centerline"].append(dict(id=l["id"], lane_type=l["lane_type"], direction=l.get("direction"),
                                         is_intersection=l["is_intersection"], intersection_id=l.get("intersection_id"),
                                         successors=l["successors"], predecessors=l["predecessors"],
                                         left_neighbor_id=l.get("left_neighbor_id"), right_neighbor_id=l.get("right_neighbor_id"),
                                         width_m=l.get("width_m"), closed=False, color=col, points=r3(l["centerline"])))
        for side in ("left", "right"):
            L["lane_boundary"].append(dict(id=l["id"], side=side, mark_type=l[f"{side}_mark_type"],
                                           is_intersection=l["is_intersection"], closed=False,
                                           color=LAYER_RGB["connector"] if l["is_intersection"] else LAYER_RGB["lane_boundary"],
                                           points=r3(l[f"{side}_boundary"])))
    for x in hd["crosswalks"]:
        poly = [x["edge1"][0], x["edge1"][1], x["edge2"][1], x["edge2"][0]]
        L["crosswalk"].append(dict(id=x["id"], closed=True, color=LAYER_RGB["crosswalk"], points=r3(poly),
                                   edge1=r3(x["edge1"]), edge2=r3(x["edge2"])))
    for s in hd["stop_lines"]:
        L["stop_line"].append(dict(id=s["id"], closed=False, color=LAYER_RGB["stop_line"], points=r3(s["points"])))
    for it in hd["intersections"]:
        L["intersection"].append(dict(id=it["id"], closed=True, color=LAYER_RGB["intersection"], points=r3(it["polygon"]),
                                      lane_ids=it.get("lane_ids", []), crosswalk_ids=it.get("crosswalk_ids", []),
                                      stop_line_ids=it.get("stop_line_ids", [])))
    return L


def write_ply(path, layers, comment):
    V, E = [], []
    for name, items in layers.items():
        for it in items:
            P = it["points"]
            if len(P) < 2:
                continue
            b = len(V)
            V += P
            n = len(P)
            segs = [(b + i, b + i + 1) for i in range(n - 1)]
            if it.get("closed"):
                segs.append((b + n - 1, b))
            E += [(a, c, *it["color"]) for a, c in segs]
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        for c in comment:
            f.write(f"comment {c}\n")
        f.write(f"element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n")
        f.write(f"element edge {len(E)}\nproperty int vertex1\nproperty int vertex2\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        f.writelines(f"{p[0]} {p[1]} {p[2]}\n" for p in V)
        f.writelines(f"{e[0]} {e[1]} {e[2]} {e[3]} {e[4]}\n" for e in E)
    return len(V), len(E)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "hdmap_edit.json")
    hd = json.load(open(src))
    saved = time.strftime("%Y%m%d_%H%M", time.localtime(os.path.getmtime(src)))
    out = os.path.join(OUT, "export", f"hdmap3d_{saved}")
    os.makedirs(out, exist_ok=True)

    layers = build_layers(hd)
    T_cp = T_calib_from_pcd()
    doc = dict(
        version=saved, source=os.path.abspath(src), recording="20261125_125612",
        frame=dict(name="map", units="m",
                   description="Ouster calibration frame (x forward, y left, z up) of LiDAR scan 0. "
                               "Not georeferenced (the recording has no GPS)."),
        lidar_frames=dict(
            calib="Ouster sensor/calibration frame of a scan (x forward, y left, z up). X_map = T_map_from_calib(scan) @ X_calib",
            os_lidar="frame of the raw .pcd points. X_calib = T_calib_from_os_lidar @ X_os_lidar"),
        T_calib_from_os_lidar=np.round(T_cp, 6).tolist(),
        poses="poses.csv: per scan T_map_from_calib (LiDAR odometry + loop closure, ~3 cm consistency)",
        z="z is the road surface height in the map frame",
        counts={k: len(v) for k, v in layers.items()},
        layers=layers)
    json.dump(doc, open(os.path.join(out, "hdmap3d.json"), "w"))

    nv, ne = write_ply(os.path.join(out, "hdmap3d.ply"), layers,
                       [f"hdmap_labeling map {saved}", "frame: map = Ouster calibration frame of LiDAR scan 0 (x fwd, y left, z up), metres",
                        "see hdmap3d.json for ids/attributes and poses.csv for map<-lidar per scan"])

    P = np.load(os.path.join(OUT, "poses.npz"))
    with open(os.path.join(out, "poses.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scan_index", "ros_stamp_ns", "wall_time_ns"] + [f"T{r}{c}" for r in range(4) for c in range(4)])
        for i in range(len(P["index"])):
            w.writerow([int(P["index"][i]), int(P["ros_ns"][i]), int(P["wall_ns"][i])] +
                       [f"{v:.7f}" for v in P["poses"][i].reshape(-1)])

    for fn in ("log_map_archive_20261125_125612.json", "extras_20261125_125612.json"):
        p = os.path.join(OUT, "export", fn)
        if os.path.exists(p) and os.path.getmtime(p) >= os.path.getmtime(src) - 5:
            shutil.copy(p, out)
    shutil.copy(os.path.join(HERE, "tool", "hdmap_overlay.py"), out)
    shutil.copy(os.path.join(HERE, "tool", "hdmap3d_README.md"), os.path.join(out, "README.md"))
    print("wrote", out)
    print(" ", {k: len(v) for k, v in layers.items()})
    print(f"  ply: {nv} vertices, {ne} edges; poses: {len(P['index'])} scans")


if __name__ == "__main__":
    main()
