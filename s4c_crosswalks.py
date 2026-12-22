"""Step 4c: crosswalks (zebra/continental bar groups, or ladder pairs of transverse
lines) and stop lines from the 0.05 m paint raster (world frame).
Writes output/crosswalks.json, output/stoplines.json and a raster mask used to
suppress them in line tracking."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402
from frenet import RefLine, grid  # noqa: E402
import s2_ground_map as s2  # noqa: E402

BEV = os.path.join(OUT, "bev")
RES = 0.05


def to_world(g, pts_rc):
    """pixel (col, row) -> world xy (cell centres)."""
    pts_rc = np.asarray(pts_rc, float)
    return np.stack([g["x0"] + (pts_rc[:, 0] + 0.5) * RES, g["y0"] + (pts_rc[:, 1] + 0.5) * RES], 1)


def rect_info(pts_xy):
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts_xy.astype(np.float32))
    box = cv2.boxPoints(((cx, cy), (w, h), ang))
    if w < h:
        w, h = h, w
        ang += 90
    a = np.radians(ang)
    axis = np.array([np.cos(a), np.sin(a)])  # long axis
    return dict(c=np.array([cx, cy]), L=w, W=h, axis=axis, box=box)


def main():
    g = json.load(open(os.path.join(BEV, "grid.json")))
    paint = np.load(os.path.join(BEV, "paint.npy")).astype(np.float32)
    m = (paint > 0.45).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    comps = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] * RES * RES
        if area < 0.25 or area > 60:
            continue
        x, y, w, h = stats[i, :4]
        sub = lab[y:y + h, x:x + w] == i
        ys, xs = np.nonzero(sub)
        xy = to_world(g, np.stack([xs + x, ys + y], 1))
        r = rect_info(xy)
        fill = area / max(r["L"] * r["W"], 1e-6)
        r.update(area=area, fill=fill, idx=i, bbox=(x, y, w, h))
        comps.append(r)
    bars = [c for c in comps if 0.25 <= c["W"] <= 1.0 and 1.0 <= c["L"] <= 5.0 and c["fill"] > 0.55]
    print("components", len(comps), "bar candidates", len(bars))
    # --- group bars into crosswalks
    parent = list(range(len(bars)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(bars)):
        for j in range(i + 1, len(bars)):
            a, b = bars[i], bars[j]
            if abs(np.dot(a["axis"], b["axis"])) < np.cos(np.radians(15)):
                continue
            dv = b["c"] - a["c"]
            along = abs(np.dot(dv, a["axis"]))          # offset along bar axis
            across = abs(np.dot(dv, [-a["axis"][1], a["axis"][0]]))
            if along < 1.2 and 0.5 < across < 2.6 and abs(a["L"] - b["L"]) < 1.5:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(len(bars)):
        groups.setdefault(find(i), []).append(i)
    crosswalks, used = [], set()
    for gi, members in groups.items():
        if len(members) < 3:
            continue
        pts = np.concatenate([bars[k]["box"] for k in members])
        r = rect_info(pts)
        # crosswalk long axis = walking direction (across the road)
        c, ax = r["c"], r["axis"]
        nrm = np.array([-ax[1], ax[0]])
        half_l, half_w = r["L"] / 2 + 0.3, r["W"] / 2 + 0.1
        e1 = [c - ax * half_l + nrm * half_w, c + ax * half_l + nrm * half_w]
        e2 = [c - ax * half_l - nrm * half_w, c + ax * half_l - nrm * half_w]
        crosswalks.append(dict(style="continental", bars=len(members), edge1=np.round(e1, 3).tolist(),
                               edge2=np.round(e2, 3).tolist(), length_m=round(2 * half_l, 2),
                               width_m=round(2 * half_w, 2)))
        used.update(members)
    # --- stop lines (isolated wide transverse lines) + ladder crosswalk pairs
    cand = [c for c in comps if 0.25 <= c["W"] <= 0.85 and 2.0 <= c["L"] <= 16 and c["fill"] > 0.6]
    cand = [c for c in cand if not any(c is bars[k] for k in used)]
    # drop candidates inside a crosswalk
    def inside_xw(p):
        for x in crosswalks:
            poly = np.array([x["edge1"][0], x["edge1"][1], x["edge2"][1], x["edge2"][0]], np.float32)
            if cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True) > -0.3:
                return True
        return False
    cand = [c for c in cand if not inside_xw(c["c"])]
    # ladder pairs
    paired = set()
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            a, b = cand[i], cand[j]
            if abs(np.dot(a["axis"], b["axis"])) < np.cos(np.radians(10)):
                continue
            dv = b["c"] - a["c"]
            across = abs(np.dot(dv, [-a["axis"][1], a["axis"][0]]))
            along = abs(np.dot(dv, a["axis"]))
            if 1.8 < across < 4.5 and along < 2.0 and min(a["L"], b["L"]) > 3.0:
                ax = a["axis"]
                pa = np.array([a["c"] - ax * a["L"] / 2, a["c"] + ax * a["L"] / 2])
                pb = np.array([b["c"] - ax * b["L"] / 2, b["c"] + ax * b["L"] / 2])
                if np.dot(pb[1] - pb[0], ax) < 0:
                    pb = pb[::-1]
                crosswalks.append(dict(style="ladder", bars=0, edge1=np.round(pa, 3).tolist(),
                                       edge2=np.round(pb, 3).tolist(),
                                       length_m=round(float(max(a["L"], b["L"])), 2), width_m=round(float(across), 2)))
                paired.update([i, j])
    stoplines = []
    for i, c in enumerate(cand):
        if i in paired:
            continue
        ax = c["axis"]
        p = [c["c"] - ax * c["L"] / 2, c["c"] + ax * c["L"] / 2]
        stoplines.append(dict(points=np.round(p, 3).tolist(), length_m=round(float(c["L"]), 2),
                              width_m=round(float(c["W"]), 2)))
    # stop lines must be roughly perpendicular to a road direction: compare with ref path
    ref = RefLine(s2.load_poses())
    keep = []
    for sl in stoplines:
        p = np.array(sl["points"])
        mid = p.mean(0)
        s, d = ref.to_frenet(mid[None])
        i = int(np.clip(s[0] / ref.ds, 0, len(ref.s) - 1))
        ang = abs(np.dot((p[1] - p[0]) / np.linalg.norm(p[1] - p[0]), ref.t[i]))
        sl["perp_to_route"] = bool(ang < np.cos(np.radians(60)))
        sl["route_s"] = float(s[0])
        sl["route_d"] = float(d[0])
        # keep: perpendicular to the driven road, or parallel to it but off-road (cross-street stop line)
        if sl["perp_to_route"] or (abs(d[0]) > 6 and sl["width_m"] >= 0.4):
            keep.append(sl)
    stoplines = keep
    # transverse stop lines in the route-aligned strip (catches lines touching lane lines)
    from frenet import sample_strip
    xmask = np.zeros_like(m)
    for x in crosswalks:
        poly = np.array([x["edge1"][0], x["edge1"][1], x["edge2"][1], x["edge2"][0]])
        cv2.fillPoly(xmask, [np.stack([(poly[:, 0] - g["x0"]) / RES, (poly[:, 1] - g["y0"]) / RES], 1).astype(np.int32)], 1)
    Ps = np.nan_to_num(np.load(os.path.join(OUT, "strip_paint.npy")).astype(np.float32))
    Ms, dv = sample_strip(xmask.astype(np.float32), g, RES, ref, order=0, cval=0)
    bin_ = ((Ps > 0.5) & (Ms < 0.5)).astype(np.uint8)
    tr = cv2.morphologyEx(bin_, cv2.MORPH_OPEN, np.ones((1, 30), np.uint8))   # >= 1.5 m across the road
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(tr, connectivity=8)
    for i in range(1, n2):
        rows = st2[i, cv2.CC_STAT_HEIGHT] * 0.1
        wd = st2[i, cv2.CC_STAT_WIDTH] * 0.05
        if 0.2 <= rows <= 0.9 and wd >= 2.0:
            ys, xs = np.nonzero(lab2[st2[i, 1]:st2[i, 1] + st2[i, 3], st2[i, 0]:st2[i, 0] + st2[i, 2]] == i)
            s_c = (st2[i, 1] + ys.mean()) * 0.1
            d0, d1 = dv[st2[i, 0]], dv[st2[i, 0] + st2[i, 2] - 1]
            p = ref.to_world(np.array([s_c, s_c]), np.array([d0, d1]))
            if any(np.linalg.norm(np.mean(sl["points"], 0) - p.mean(0)) < 1.5 for sl in stoplines):
                continue
            stoplines.append(dict(points=np.round(p, 3).tolist(), length_m=round(float(wd), 2), width_m=round(rows, 2),
                                  perp_to_route=True, route_s=float(s_c), route_d=float((d0 + d1) / 2), source="strip"))
    for i, x in enumerate(crosswalks):
        x["id"] = i
        mid = np.mean(np.array(x["edge1"] + x["edge2"]), 0)
        s, d = ref.to_frenet(mid[None])
        x["route_s"], x["route_d"] = float(s[0]), float(d[0])
    for i, x in enumerate(stoplines):
        x["id"] = i
    json.dump(crosswalks, open(os.path.join(OUT, "crosswalks.json"), "w"), indent=1)
    json.dump(stoplines, open(os.path.join(OUT, "stoplines.json"), "w"), indent=1)
    # suppression mask (crosswalk polygons + stop lines + all bar components)
    mask = np.zeros_like(m)
    def w2p(xy):
        xy = np.asarray(xy)
        return np.stack([(xy[:, 0] - g["x0"]) / RES, (xy[:, 1] - g["y0"]) / RES], 1).astype(np.int32)
    for x in crosswalks:
        poly = np.array([x["edge1"][0], x["edge1"][1], x["edge2"][1], x["edge2"][0]])
        cv2.fillPoly(mask, [w2p(poly)], 1)
    for sl in stoplines:
        cv2.polylines(mask, [w2p(sl["points"])], False, 1, thickness=int(1.0 / RES))
    np.save(os.path.join(OUT, "crosswalks_stoplines_mask.npy"), mask)
    print("crosswalks", len(crosswalks), "stop lines", len(stoplines))
    for x in crosswalks:
        print(" xw", x["id"], x["style"], x["bars"], f"s={x['route_s']:.0f} d={x['route_d']:+.1f} L={x['length_m']} W={x['width_m']}")
    for x in stoplines:
        print(" sl", x["id"], f"s={x['route_s']:.0f} d={x['route_d']:+.1f} L={x['length_m']} W={x['width_m']} perp={x['perp_to_route']}")


if __name__ == "__main__":
    main()
