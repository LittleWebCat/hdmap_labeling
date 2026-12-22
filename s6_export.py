"""Step 6: export the (reviewed) map to Argoverse 2 vector-map JSON + extras.

usage: python s6_export.py [hdmap.json]   (default: output/hdmap_edit.json, else hdmap_auto.json)

Writes output/export/
  log_map_archive_20261125_125612.json   AV2 format: lane_segments, pedestrian_crossings, drivable_areas
  extras_20261125_125612.json            elements AV2 has no slot for: stop lines, intersections,
                                         painted lane lines / curbs, parking lanes, lane centerlines
"""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402

AV2_MARKS = {"DASH_SOLID_YELLOW", "DASH_SOLID_WHITE", "DASHED_WHITE", "DASHED_YELLOW", "DOUBLE_SOLID_YELLOW",
             "DOUBLE_SOLID_WHITE", "DOUBLE_DASH_YELLOW", "DOUBLE_DASH_WHITE", "SOLID_YELLOW", "SOLID_WHITE",
             "SOLID_DASH_WHITE", "SOLID_DASH_YELLOW", "SOLID_BLUE", "NONE", "UNKNOWN"}


def pts3(p):
    return [dict(x=float(a[0]), y=float(a[1]), z=float(a[2] if len(a) > 2 else 0.0)) for a in p]


def mark(m):
    if m in AV2_MARKS:
        return m
    return "NONE" if m in ("CURB", "VIRTUAL_EDGE", "PARKING_EDGE", None) else "UNKNOWN"


def drivable_polygons(hd, res=0.2):
    polys = []
    for l in hd["lanes"]:
        polys.append(np.vstack([np.array(l["left_boundary"])[:, :2], np.array(l["right_boundary"])[::-1, :2]]))
    for it in hd.get("intersections", []):
        polys.append(np.array(it["polygon"])[:, :2])
    if not polys:
        return []
    allp = np.vstack(polys)
    x0, y0 = allp.min(0) - 2
    x1, y1 = allp.max(0) + 2
    W, H = int((x1 - x0) / res) + 1, int((y1 - y0) / res) + 1
    m = np.zeros((H, W), np.uint8)
    for p in polys:
        q = np.stack([(p[:, 0] - x0) / res, (p[:, 1] - y0) / res], 1).round().astype(np.int32)
        cv2.fillPoly(m, [q], 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # AV2 polygons have no holes: cut rings (e.g. a loop around a block) into simple pieces
    for _ in range(20):
        cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        holes = [c for i, c in enumerate(cnts) if hier[0][i][3] != -1 and cv2.contourArea(c) > 4]
        if not holes:
            break
        h = max(holes, key=cv2.contourArea)
        cx = int(h[:, 0, 0].mean())
        m[:, cx:cx + 2] = 0
    cnts, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    zs = np.vstack([np.array(l["centerline"]) for l in hd["lanes"]])
    for i, c in enumerate(cnts):
        if hier[0][i][3] != -1 or cv2.contourArea(c) < 20:   # outer rings only
            continue
        c = cv2.approxPolyDP(c, 1.0, True)[:, 0, :].astype(float)
        xy = np.stack([x0 + c[:, 0] * res, y0 + c[:, 1] * res], 1)
        # z from nearest lane centerline vertex
        d = ((xy[:, None, :] - zs[None, :, :2]) ** 2).sum(-1)
        z = zs[np.argmin(d, 1), 2]
        out.append(np.c_[xy, z])
    return out


def export(hd, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rec = hd["meta"].get("recording", "map")
    lane_segments, extras_parking = {}, []
    ids = {l["id"] for l in hd["lanes"] if l["lane_type"] in ("VEHICLE", "BIKE", "BUS")}
    for l in hd["lanes"]:
        if l["lane_type"] not in ("VEHICLE", "BIKE", "BUS"):
            extras_parking.append(l)
            continue
        lane_segments[str(l["id"])] = dict(
            id=int(l["id"]), is_intersection=bool(l["is_intersection"]), lane_type=l["lane_type"],
            left_lane_boundary=pts3(l["left_boundary"]), right_lane_boundary=pts3(l["right_boundary"]),
            left_lane_mark_type=mark(l["left_mark_type"]), right_lane_mark_type=mark(l["right_mark_type"]),
            left_neighbor_id=l["left_neighbor_id"] if l["left_neighbor_id"] in ids else None,
            right_neighbor_id=l["right_neighbor_id"] if l["right_neighbor_id"] in ids else None,
            predecessors=[int(i) for i in l["predecessors"] if i in ids],
            successors=[int(i) for i in l["successors"] if i in ids])
    base = 100000
    peds = {}
    for x in hd.get("crosswalks", []):
        pid = base + int(x["id"])
        peds[str(pid)] = dict(id=pid, edge1=pts3(x["edge1"]), edge2=pts3(x["edge2"]))
    das = {}
    for i, p in enumerate(drivable_polygons(hd)):
        did = 200000 + i
        das[str(did)] = dict(id=did, area_boundary=pts3(p))
    av2 = dict(pedestrian_crossings=peds, lane_segments=lane_segments, drivable_areas=das)
    f1 = os.path.join(out_dir, f"log_map_archive_{rec}.json")
    json.dump(av2, open(f1, "w"))
    extras = dict(
        frame=hd["meta"]["frame"], georeferenced=hd["meta"].get("georeferenced", False),
        note="AV2 lane_segments carry boundaries + mark types; these extras hold elements AV2 has no slot for.",
        lane_centerlines={str(l["id"]): pts3(l["centerline"]) for l in hd["lanes"]},
        stop_lines=[dict(id=s["id"], points=pts3(s["points"])) for s in hd.get("stop_lines", [])],
        intersections=[dict(id=i["id"], polygon=pts3(i["polygon"]), lane_segment_ids=i.get("lane_ids", []),
                            pedestrian_crossing_ids=[base + c for c in i.get("crosswalk_ids", [])],
                            stop_line_ids=i.get("stop_line_ids", [])) for i in hd.get("intersections", [])],
        lane_lines=[dict(id=ln["id"], kind=ln["kind"], mark_type=ln["mark_type"], virtual=ln["virtual"],
                         points=pts3(ln["points"])) for ln in hd["lane_lines"]],
        parking_lanes=[dict(id=l["id"], left_lane_boundary=pts3(l["left_boundary"]),
                            right_lane_boundary=pts3(l["right_boundary"])) for l in extras_parking])
    f2 = os.path.join(out_dir, f"extras_{rec}.json")
    json.dump(extras, open(f2, "w"))
    return f1, f2, dict(lane_segments=len(lane_segments), pedestrian_crossings=len(peds), drivable_areas=len(das),
                        stop_lines=len(extras["stop_lines"]), intersections=len(extras["intersections"]))


if __name__ == "__main__":
    f = sys.argv[1] if len(sys.argv) > 1 else (os.path.join(OUT, "hdmap_edit.json")
                                               if os.path.exists(os.path.join(OUT, "hdmap_edit.json"))
                                               else os.path.join(OUT, "hdmap_auto.json"))
    hd = json.load(open(f))
    print(export(hd, os.path.join(OUT, "export")))
