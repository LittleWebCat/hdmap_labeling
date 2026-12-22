"""Step 7: automatic map QA. Geometry, topology and evidence checks.

usage: python s7_qa.py [hdmap.json]  -> prints a summary, writes output/qa_report.json
Also used live by the review tool (tool/server.py -> run_qa).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402

AV2_MARKS = {"DASH_SOLID_YELLOW", "DASH_SOLID_WHITE", "DASHED_WHITE", "DASHED_YELLOW", "DOUBLE_SOLID_YELLOW",
             "DOUBLE_SOLID_WHITE", "DOUBLE_DASH_YELLOW", "DOUBLE_DASH_WHITE", "SOLID_YELLOW", "SOLID_WHITE",
             "SOLID_DASH_WHITE", "SOLID_DASH_YELLOW", "SOLID_BLUE", "NONE", "UNKNOWN"}

_PAINT = None


def paint_support(pts):
    """fraction of points with paint evidence within 0.2 m (LiDAR/camera paint raster)."""
    global _PAINT
    if _PAINT is None:
        g = json.load(open(os.path.join(OUT, "bev", "grid.json")))
        _PAINT = (np.load(os.path.join(OUT, "bev", "paint.npy"), mmap_mode="r"), g)
    P, g = _PAINT
    pts = np.asarray(pts)[:, :2]
    c = ((pts[:, 0] - g["x0"]) / 0.05).astype(int)
    r = ((pts[:, 1] - g["y0"]) / 0.05).astype(int)
    hit = []
    for ci, ri in zip(c, r):
        if 4 <= ri < P.shape[0] - 4 and 4 <= ci < P.shape[1] - 4:
            hit.append(float(np.max(P[ri - 4:ri + 5, ci - 4:ci + 5])) > 0.45)
        else:
            hit.append(False)
    return float(np.mean(hit)) if hit else 0.0


def seglen(p):
    return np.linalg.norm(np.diff(np.asarray(p)[:, :2], axis=0), axis=1)


def headings(p):
    d = np.diff(np.asarray(p)[:, :2], axis=0)
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def resample1(p, step):
    p = np.asarray(p, float)[:, :2]
    sl = seglen(p)
    cs = np.r_[0, np.cumsum(sl)]
    if cs[-1] < step * 2:
        return p
    t = np.arange(0, cs[-1], step)
    return np.stack([np.interp(t, cs, p[:, 0]), np.interp(t, cs, p[:, 1])], 1)


def run_qa(hd):
    issues = []

    def add(sev, kind, elem, idx, msg, where):
        issues.append(dict(severity=sev, check=kind, element=elem, id=idx, message=msg,
                           x=float(where[0]), y=float(where[1])))

    lanes = {l["id"]: l for l in hd["lanes"]}
    for l in hd["lanes"]:
        lb, rb, cl = (np.asarray(l[k], float) for k in ("left_boundary", "right_boundary", "centerline"))
        mid = cl[len(cl) // 2]
        if len(cl) < 2 or len(lb) < 2 or len(rb) < 2:
            add("error", "geometry", "lane", l["id"], "lane has < 2 points", mid)
            continue
        for name, p in (("left", lb), ("right", rb), ("center", cl)):
            sl = seglen(p)
            if sl.max() > 2.5:
                add("warn", "continuity", "lane", l["id"], f"{name} boundary has a {sl.max():.1f} m jump", p[np.argmax(sl)])
            pr = resample1(p, 1.0)
            if len(pr) > 3:
                dh = np.degrees(np.abs(np.diff(headings(pr))))
                lim = 16 if l["is_intersection"] else 8     # deg per 1 m step (~R 3.5 m / 7 m)
                if dh.max() > lim:
                    add("warn", "smoothness", "lane", l["id"], f"{name} kink {dh.max():.0f} deg/m", pr[np.argmax(dh) + 1])
        # width & crossing (measure across: nearest right point to each left point)
        d = np.linalg.norm(lb[:, None, :2] - rb[None, :, :2], axis=2).min(1)
        w_lo, w_hi = (1.8, 3.5) if l["lane_type"] == "PARKING" else (2.3, 5.8)
        if not l["is_intersection"]:
            if np.median(d) < w_lo or np.median(d) > w_hi:
                add("warn", "width", "lane", l["id"], f"median width {np.median(d):.2f} m", mid)
            if d.max() - d.min() > 1.6 and len(d) > 10:
                add("info", "width", "lane", l["id"], f"width varies {d.min():.1f}-{d.max():.1f} m", lb[np.argmax(d)])
        # left must be on the left of the centerline direction
        t = cl[-1, :2] - cl[0, :2]
        v = lb[len(lb) // 2, :2] - cl[len(cl) // 2, :2]
        if t[0] * v[1] - t[1] * v[0] < 0:
            add("error", "orientation", "lane", l["id"], "left/right boundaries swapped vs travel direction", mid)
        for k in ("left_mark_type", "right_mark_type"):
            if l[k] not in AV2_MARKS:
                add("warn", "attribute", "lane", l["id"], f"{k}={l[k]} not an AV2 mark type", mid)
        # topology
        for s in l["successors"]:
            if s not in lanes:
                add("error", "topology", "lane", l["id"], f"successor {s} missing", mid)
                continue
            nb = lanes[s]
            q0 = np.asarray(nb["centerline"])[0, :2]
            # successor must start inside this lane's end cross-section (continuation / split),
            # or this lane must end inside the successor's start cross-section (merge)
            def inside(q, a, b):
                v = b - a
                t = np.dot(q - a, v) / max(np.dot(v, v), 1e-9)
                return -0.05 <= t <= 1.05 and np.linalg.norm(a + np.clip(t, 0, 1) * v - q) < 0.6
            ok = inside(q0, lb[-1, :2], rb[-1, :2]) or inside(cl[-1, :2], np.asarray(nb["left_boundary"])[0, :2],
                                                               np.asarray(nb["right_boundary"])[0, :2])
            gap = np.linalg.norm(cl[-1, :2] - q0)
            if not ok and gap > 0.5:
                add("warn", "topology", "lane", l["id"], f"successor {s} starts {gap:.1f} m away", cl[-1])
            h1 = cl[-1, :2] - cl[max(-4, -len(cl)), :2]
            c2 = np.asarray(lanes[s]["centerline"])
            h2 = c2[min(3, len(c2) - 1), :2] - c2[0, :2]
            cosang = np.dot(h1, h2) / max(np.linalg.norm(h1) * np.linalg.norm(h2), 1e-9)
            if cosang < np.cos(np.radians(30)):
                add("warn", "topology", "lane", l["id"], f"heading jump to successor {s}", cl[-1])
            if l["id"] not in lanes[s]["predecessors"]:
                add("info", "topology", "lane", l["id"], f"successor {s} does not list {l['id']} as predecessor", cl[-1])
        for nb in ("left_neighbor_id", "right_neighbor_id"):
            if l[nb] is not None and l[nb] not in lanes:
                add("error", "topology", "lane", l["id"], f"{nb} {l[nb]} missing", mid)
        if l["lane_type"] == "PARKING":
            continue
        if not l["successors"]:
            add("info", "dead_end", "lane", l["id"], "no successor (map edge or missing link)", cl[-1])
        if not l["predecessors"]:
            add("info", "dead_end", "lane", l["id"], "no predecessor (map edge or missing link)", cl[0])
    # painted boundaries must be supported by paint evidence
    for ln in hd["lane_lines"]:
        p = np.asarray(ln["points"], float)
        if len(p) < 2:
            add("error", "geometry", "lane_line", ln["id"], "line has < 2 points", p[0] if len(p) else (0, 0))
            continue
        if ln["kind"] == "line" and not ln["virtual"] and ln["mark_type"] not in ("NONE",):
            sup = paint_support(p[:: max(1, len(p) // 60)])
            need = 0.15 if "DASH" in ln["mark_type"] else 0.6
            if sup < need:
                add("warn", "evidence", "lane_line", ln["id"], f"{ln['mark_type']} has paint support {sup:.0%}", p[len(p) // 2])
        sl = seglen(p)
        if sl.max() > 3.0 and ln.get("source", "auto") == "auto":   # long straight segments drawn / edited by hand are intentional
            add("warn", "continuity", "lane_line", ln["id"], f"{sl.max():.1f} m jump", p[np.argmax(sl)])
    for x in hd.get("crosswalks", []):
        e1, e2 = np.asarray(x["edge1"])[:, :2], np.asarray(x["edge2"])[:, :2]
        L = np.linalg.norm(e1[1] - e1[0])
        W = np.linalg.norm(e1.mean(0) - e2.mean(0))
        c = (e1.mean(0) + e2.mean(0)) / 2
        if not (1.5 <= W <= 6.5):
            add("warn", "geometry", "crosswalk", x["id"], f"crosswalk width {W:.1f} m", c)
        if L < 3:
            add("warn", "geometry", "crosswalk", x["id"], f"crosswalk length {L:.1f} m", c)
        if np.dot(e1[1] - e1[0], e2[1] - e2[0]) < 0:
            add("warn", "orientation", "crosswalk", x["id"], "edge1/edge2 point in opposite directions", c)
    # stop lines should sit on a lane end / in an intersection
    ends = [np.asarray(l["centerline"])[-1, :2] for l in hd["lanes"] if not l["is_intersection"]]
    for s in hd.get("stop_lines", []):
        p = np.asarray(s["points"])[:, :2]
        c = p.mean(0)
        if np.linalg.norm(p[-1] - p[0]) < 1.5:
            add("warn", "geometry", "stop_line", s["id"], "stop line shorter than 1.5 m", c)
        if ends and min(np.linalg.norm(e - c) for e in ends) > 12:
            add("info", "context", "stop_line", s["id"], "no lane ends near this stop line", c)
    for it in hd.get("intersections", []):
        p = np.asarray(it["polygon"])[:, :2]
        if len(p) < 3:
            add("error", "geometry", "intersection", it["id"], "polygon < 3 points", p[0])
        if not it.get("lane_ids"):
            add("warn", "topology", "intersection", it["id"], "intersection has no connector lanes", p.mean(0))
    order = {"error": 0, "warn": 1, "info": 2}
    issues.sort(key=lambda i: (order[i["severity"]], i["check"], i["element"], i["id"]))
    return issues


def summary(issues):
    from collections import Counter
    return dict(Counter(f"{i['severity']}:{i['check']}" for i in issues))


if __name__ == "__main__":
    f = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "hdmap_auto.json")
    hd = json.load(open(f))
    iss = run_qa(hd)
    json.dump(dict(source=f, summary=summary(iss), issues=iss), open(os.path.join(OUT, "qa_report.json"), "w"), indent=1)
    print(json.dumps(summary(iss), indent=1))
    for i in iss:
        if i["severity"] != "info":
            print(f"{i['severity']:5s} {i['check']:12s} {i['element']} {i['id']}: {i['message']}  @({i['x']:.1f},{i['y']:.1f})")
