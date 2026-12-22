"""Step 5: assemble a lane-level map (route roads + intersection arms).

inputs : tracks_lines.json, tracks_curbs.json, crosswalks.json, stoplines.json, BEV rasters
output : output/hdmap_auto.json  (editable schema; exported to AV2 by s6_export.py)
"""
import json
import os
import sys
import warnings

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402
from frenet import RefLine, grid, sample_strip  # noqa: E402
import s2_ground_map as s2  # noqa: E402
import s4b_lines as LN  # noqa: E402
import s4d_curbs as CB  # noqa: E402

warnings.filterwarnings("ignore")
STEP = 0.5
YELLOW_T = 0.06
BEV = os.path.join(OUT, "bev")


# ================================================================ geometry utils
def heading_at(xy, end, n=8):
    xy = np.asarray(xy)[:, :2]
    if len(xy) < 2:
        return np.array([1.0, 0.0])
    a, b = (xy[max(-n, -len(xy))], xy[-1]) if end else (xy[0], xy[min(n - 1, len(xy) - 1)])
    v = b - a
    return v / max(np.linalg.norm(v), 1e-9)


def mark_type(pattern, yellow, double):
    if pattern in ("none", "virtual", None):
        return "NONE"
    col = "YELLOW" if yellow else "WHITE"
    if pattern == "solid":
        return f"DOUBLE_SOLID_{col}" if double else f"SOLID_{col}"
    if pattern == "dashed":
        return f"DOUBLE_DASH_{col}" if double else f"DASHED_{col}"
    return "UNKNOWN"


def bezier(p0, h0, p1, h1, step=0.5):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    dist = np.linalg.norm(p1 - p0)
    # try a quadratic through the intersection of the heading rays (natural turn arc)
    A = np.array([h0, -h1]).T
    ctrl = None
    if abs(np.linalg.det(A)) > 1e-3:
        t, u = np.linalg.solve(A, p1 - p0)
        if 0.2 * dist < t < 2.5 * dist and 0.2 * dist < u < 2.5 * dist:
            ctrl = p0 + t * h0
    n = max(int(dist / step * 1.4), 4)
    tt = np.linspace(0, 1, n)[:, None]
    if ctrl is not None:
        return (1 - tt) ** 2 * p0 + 2 * (1 - tt) * tt * ctrl + tt ** 2 * p1
    k = dist * 0.4
    c0, c1 = p0 + h0 * k, p1 - h1 * k
    return (1 - tt) ** 3 * p0 + 3 * (1 - tt) ** 2 * tt * c0 + 3 * (1 - tt) * tt ** 2 * c1 + tt ** 3 * p1


def offset_polyline(c, off):
    c = np.asarray(c)
    t = np.gradient(c, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    n = np.stack([-t[:, 1], t[:, 0]], 1)
    return c + n * np.asarray(off).reshape(-1, 1)


# ================================================================ boundaries
class Boundary:
    _next = 0

    def __init__(self, kind, xy, marks, ref, meta=None, road="route"):
        self.id = Boundary._next
        Boundary._next += 1
        self.kind, self.road = kind, road
        self.xy = np.asarray(xy, float)
        self.marks = list(marks)
        self.s, self.d = ref.to_frenet(self.xy)
        o = np.argsort(self.s)
        self._so, self._do = self.s[o], self.d[o]
        self.meta = meta or {}

    def active(self, s, tol=0.25):
        return self._so[0] - tol <= s <= self._so[-1] + tol

    def d_at(self, s):
        return float(np.interp(s, self._so, self._do))

    def mark_at(self, s):
        return self.marks[int(np.argmin(np.abs(self.s - s)))]


def line_items_from_tracks(tracks):
    items = []
    for t in tracks:
        ss = np.array(t["s"])
        marks = []
        for s in ss:
            r = next((r for r in t["runs"] if r["s0"] - 0.6 <= s <= r["s1"] + 0.6), t["runs"][-1])
            marks.append(mark_type(r["pattern"], (r["yellow"] or 0) > YELLOW_T, r["double"]))
        yl = np.mean([(r["yellow"] or 0) > YELLOW_T for r in t["runs"]]) > 0.5
        items.append(dict(xy=np.array(t["xy"]), marks=marks, yellow=bool(yl), src=[t["id"]]))
    return items


def link_items(items, max_gap=26.0, same_colour=True, gap_ok=None):
    """join collinear broken polylines in world space."""
    changed = True
    while changed:
        changed = False
        best = None
        for i, a in enumerate(items):
            ha, pa = heading_at(a["xy"], True), a["xy"][-1]
            for j, b in enumerate(items):
                if i == j or (same_colour and a.get("yellow") != b.get("yellow")):
                    continue
                v = b["xy"][0] - pa
                along = np.dot(v, ha)
                lat = abs(ha[0] * v[1] - ha[1] * v[0])
                hb = heading_at(b["xy"], False)
                ang = np.degrees(np.arccos(np.clip(np.dot(ha, hb), -1, 1)))
                if 0.3 < along <= max_gap and lat < 0.3 + 0.015 * along and ang < 12:
                    if gap_ok and not gap_ok(pa, b["xy"][0]):
                        continue
                    cost = along + 20 * lat
                    if best is None or cost < best[0]:
                        best = (cost, i, j, along)
        if best:
            _, i, j, gap = best
            a, b = items[i], items[j]
            ma, mb = a["marks"][-1], b["marks"][0]
            bm = ma if ma == mb and (("DASH" in ma and gap <= 26) or ("SOLID" in ma and gap <= 6)) else "NONE"
            br = bezier(a["xy"][-1], heading_at(a["xy"], True), b["xy"][0], heading_at(b["xy"], False))[1:-1]
            a["xy"] = np.vstack([a["xy"], br, b["xy"]])
            a["marks"] = a["marks"] + [bm] * len(br) + b["marks"]
            a["src"] = a.get("src", []) + b.get("src", [])
            a.setdefault("bridges", []).append(round(float(gap), 1))
            items.pop(j)
            changed = True
    return items


def robust_end(xy, end, near=3.0, far=15.0):
    """point + unit tangent of a polyline end, fitted on the part 3-15 m away from that end."""
    xy = np.asarray(xy)[:, :2]
    p = xy[::-1] if end else xy
    cs = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    sel = (cs >= near) & (cs <= far)
    if sel.sum() < 3:
        sel = cs <= far
    q = p[sel]
    c = q.mean(0)
    u = np.linalg.svd(q - c)[2][0]
    fwd = (p[0] - p[min(len(p) - 1, np.argmax(cs >= far) if (cs >= far).any() else len(p) - 1)])
    if np.dot(u, fwd) < 0:
        u = -u
    if not end:
        u = -u            # tangent along the polyline direction
    # anchor: projection of the extreme point onto the fitted line
    t = np.dot(p[0] - c, u)
    return c + t * u, u


def trim_curl(xy, marks, p0, h, end, tol=0.3):
    xy = np.asarray(xy)
    n = np.array([-h[1], h[0]])
    off = np.abs((xy[:, :2] - p0) @ n)
    idx = np.arange(len(xy))[::-1] if end else np.arange(len(xy))
    k = 0
    for i in idx[:12]:          # at most ~6 m trimmed
        if off[i] > tol:
            k += 1
        else:
            break
    if k == 0 or k >= len(xy) - 2:
        return xy, marks
    return (xy[:-k], marks[:-k]) if end else (xy[k:], marks[k:])


def bridge_curbs(curbs, ref, zones, max_gap=90.0):
    """bridge curb gaps (driveways, parking-lot mouths) that are not intersections."""
    out = []
    for side in ("left", "right"):
        cs = sorted([c for c in curbs if c["side"] == side], key=lambda c: c["s"][0])
        items = [dict(xy=np.array(c["xy"]), marks=["NONE"] * len(c["xy"]), s0=c["s"][0], s1=c["s"][-1],
                      d0=c["d"][0], d1=c["d"][-1], bridged=list(c["bridged"])) for c in cs]
        used = [False] * len(items)
        chains = []
        for i in range(len(items)):
            if used[i]:
                continue
            ch = items[i]
            used[i] = True
            while True:
                cand = []
                for j in range(len(items)):
                    if used[j]:
                        continue
                    b = items[j]
                    gap = b["s0"] - ch["s1"]
                    if not (0 < gap <= max_gap):
                        continue
                    if any(z["za"] - 2 < ch["s1"] + 0.5 * gap < z["zb"] + 2 or
                           (ch["s1"] < z["za"] and b["s0"] > z["zb"]) for z in zones):
                        continue
                    # lateral consistency in world, with tangents fitted 3-15 m away from the gap
                    # (curbs curl into driveways right at the gap edges)
                    pa, ha = robust_end(ch["xy"], True)
                    pb, hb = robust_end(b["xy"], False)
                    v = pb - pa
                    lat = abs(ha[0] * v[1] - ha[1] * v[0])
                    if lat < 1.0 + 0.01 * gap and np.dot(ha, hb) > 0.9:
                        cand.append((lat + 0.02 * gap, j, gap))
                if not cand:
                    break
                _, j, gap = min(cand)
                b = items[j]
                used[j] = True
                # trim curled ends (> 0.3 m off the fitted tangent line) before bridging
                pa, ha = robust_end(ch["xy"], True)
                pb, hb = robust_end(b["xy"], False)
                ch["xy"], ch["marks"] = trim_curl(ch["xy"], ch["marks"], pa, ha, True)
                b["xy"], b["marks"] = trim_curl(b["xy"], b["marks"], pb, hb, False)
                br = bezier(ch["xy"][-1], ha, b["xy"][0], hb)[1:-1]
                ch["bridged"].append([float(ch["s1"]), float(b["s0"])])
                ch["xy"] = np.vstack([ch["xy"], br, b["xy"]])
                ch["marks"] = ch["marks"] + ["VIRTUAL"] * len(br) + b["marks"]
                ch["s1"], ch["d1"] = b["s1"], b["d1"]
                ch["bridged"] += b["bridged"]
            chains.append(ch)
        for ch in chains:
            out.append(dict(side=side, xy=ch["xy"], marks=ch["marks"], bridged=ch["bridged"]))
    return out


# ================================================================ parking ticks
def parking_boundaries(P, dvals, zones=(), curb_d=None):
    """parking-stall T-marks: small paint blobs recurring at the same offset along the road.
    Returns smooth boundary tracks at the marks' road-side edge."""
    m = (P > 0.5).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, connectivity=8)
    blobs = []
    for i in range(1, n):
        h_s = st[i, cv2.CC_STAT_HEIGHT] * 0.1
        w_d = st[i, cv2.CC_STAT_WIDTH] * 0.05
        area = st[i, cv2.CC_STAT_AREA] * 0.1 * 0.05
        if 0.05 < area < 0.6 and h_s < 1.2 and 0.4 <= w_d <= 1.3:
            s = (st[i, cv2.CC_STAT_TOP] + st[i, cv2.CC_STAT_HEIGHT] / 2) * 0.1
            d0 = dvals[st[i, cv2.CC_STAT_LEFT]]
            d1 = dvals[min(st[i, cv2.CC_STAT_LEFT] + st[i, cv2.CC_STAT_WIDTH] - 1, len(dvals) - 1)]
            blobs.append((s, d0, d1))
    out = []
    blobs = np.array(blobs)
    if not len(blobs):
        return out

    def crosses_zone(s0, s1):
        return any(min(z["zb"], s1) - max(z["za"], s0) > 2.0 for z in zones)

    for side in (+1, -1):
        b = blobs[blobs[:, 1] > 1.5] if side > 0 else blobs[blobs[:, 2] < -1.5]
        b = b[np.argsort(b[:, 0])]
        inner = b[:, 1] if side > 0 else b[:, 2]
        chains = []
        for i in range(len(b)):
            best = None
            for ch in chains:
                ds = b[i, 0] - ch["s"][-1]
                if 3.5 <= ds <= 27 and abs(inner[i] - ch["d"][-1]) < 0.45 and not crosses_zone(ch["s"][-1], b[i, 0]):
                    if best is None or ds < best[0]:
                        best = (ds, ch)
            if best:
                best[1]["s"].append(b[i, 0])
                best[1]["d"].append(inner[i])
            else:
                chains.append(dict(s=[b[i, 0]], d=[inner[i]]))
        for ch in chains:
            ss, dd = np.array(ch["s"]), np.array(ch["d"])
            if len(ss) < 4:
                continue
            sp = np.median(np.diff(ss))
            if not (4.0 <= sp <= 9.5):
                continue
            if curb_d is not None:
                cd = np.array([curb_d(side, x) for x in ss])
                ok = np.isfinite(cd)
                if ok.any() and np.median(np.abs(cd[ok] - dd[ok])) < 1.2:
                    continue          # hugging the curb: not a parking lane edge
            dd = ndimage.median_filter(dd, 3, mode="nearest")
            sg = np.arange(ss[0] - 3, ss[-1] + 3, 0.5)
            out.append(dict(side=side, s=sg, d=np.interp(sg, ss, dd), n=len(ss)))
    return out


# ================================================================ lanes on a reference line
def build_lanes(ref, B, zones, P, dvals, road, s_min=0.0, s_max=None, corridor=False):
    """cross sections every STEP along `ref` -> lane segments (dicts)."""
    L = ref.L if s_max is None else min(s_max, ref.L)
    s_grid = np.arange(s_min, L, STEP)

    def zone_of(s):
        for zi, z in enumerate(zones):
            if z["za"] <= s <= z["zb"]:
                return zi
        return None

    # stretch id: index of the gap between zones
    bounds = sorted([z["za"] for z in zones] + [z["zb"] for z in zones])
    stretch = np.searchsorted(bounds, s_grid)
    sections, yellow_d, mids = [], np.full(len(s_grid), np.nan), np.full(len(s_grid), np.nan)
    for k, s in enumerate(s_grid):
        if zone_of(s) is not None:
            sections.append(None)
            continue
        act = [(b.d_at(s), b) for b in B if b.active(s)]
        lc = [(d, b) for d, b in act if b.kind == "curb" and b.meta["side"] == "left" and d > 0.5]
        rc = [(d, b) for d, b in act if b.kind == "curb" and b.meta["side"] == "right" and d < -0.5]
        lc = min(lc, key=lambda x: x[0]) if lc else None
        rc = max(rc, key=lambda x: x[0]) if rc else None
        dmax = lc[0] - 0.3 if lc else 15.0
        dmin = rc[0] + 0.3 if rc else -15.0
        inner = sorted([(d, b) for d, b in act if b.kind in ("line", "parking") and dmin < d < dmax], key=lambda x: x[0])
        merged = []
        for d, b in inner:
            if merged and d - merged[-1][0] < 0.6:
                pb = merged[-1][1]
                sc = lambda bb: (bb.meta.get("yellow", False), bb.kind == "line", len(bb.xy))
                if sc(b) > sc(pb):
                    merged[-1] = (d, b)
                continue
            merged.append((d, b))
        ys = [d for d, b in merged if b.kind == "line" and b.meta.get("yellow") and "YELLOW" in b.mark_at(s)]
        if ys:
            yellow_d[k] = np.mean([min(ys), max(ys)])
        if lc and rc:
            mids[k] = (lc[0] + rc[0]) / 2
        sections.append(([rc] if rc else []) + merged + ([lc] if lc else []))
    # divider per stretch: yellow interpolated inside the stretch, else road middle
    divider = np.full(len(s_grid), np.nan)
    for st in np.unique(stretch):
        ii = np.flatnonzero(stretch == st)
        yi = ii[np.isfinite(yellow_d[ii])]
        if len(yi):
            divider[ii] = np.interp(ii, yi, yellow_d[yi])
        else:
            mi = ii[np.isfinite(mids[ii])]
            if len(mi):
                divider[ii] = np.interp(ii, mi, ndimage.median_filter(mids[mi], 21, mode="nearest"))
    # parking-lane width per (stretch, side) from detected parking edges vs curbs
    park_w = {}
    for b in B:
        if b.kind != "parking":
            continue
        for s_b, d_b in zip(b._so[::4], b._do[::4]):
            kk = int(np.clip((s_b - s_min) / STEP, 0, len(s_grid) - 1))
            seq = sections[kk]
            if not seq:
                continue
            side = 1 if d_b > 0 else -1
            cd = [d for d, bb in seq if bb.kind == "curb" and d * side > 0]
            if cd:
                park_w.setdefault((int(stretch[kk]), side), []).append(abs(cd[0] - d_b))
    park_w = {k: float(np.median(v)) for k, v in park_w.items() if len(v) >= 5}
    cells = []
    for k, seq in enumerate(sections):
        if seq is None or len(seq) < 2:
            cells.append([])
            continue
        s = s_grid[k]
        r0 = int(np.clip(s / 0.1, 0, P.shape[0] - 1))
        lanes_here = []
        for (d0, b0), (d1, b1) in zip(seq[:-1], seq[1:]):
            w = d1 - d0
            if w < 1.2:
                continue
            if b0.meta.get("yellow") and b1.meta.get("yellow") and w < 5.0:
                c0, c1 = np.searchsorted(dvals, d0 + 0.3), np.searchsorted(dvals, d1 - 0.3)
                frac = (P[max(r0 - 40, 0):r0 + 40, c0:c1] > 0.5).mean() if c1 > c0 else 0
                if frac > 0.02 or w < 2.4:
                    continue          # painted (hatched) median
            kind = "parking" if {b0.kind, b1.kind} == {"parking", "curb"} else ("shoulder" if w < 2.3 else "lane")
            if kind == "shoulder":
                continue
            if kind == "lane" and w > 11.0 and b0.kind == "curb" and b1.kind == "curb":
                continue          # open paved area (parking lot) -> corridor lane handles it
            if kind == "lane" and w > 5.6 and b0.kind == "curb" and b1.kind == "curb":
                mid = divider[k] if np.isfinite(divider[k]) and d0 + 2 < divider[k] < d1 - 2 else (d0 + d1) / 2
                vb = f"mid{b0.id}_{b1.id}"
                lanes_here.append(dict(d0=d0, d1=mid, b0=b0.id, b1=vb, kind="lane", unmarked=True))
                lanes_here.append(dict(d0=mid, d1=d1, b0=vb, b1=b1.id, kind="lane", unmarked=True))
                continue
            if kind == "lane" and w > 5.6:
                if w > 9.0:
                    continue
                # taper: through lane keeps a standard width on the curb / outer side,
                # the remaining (growing) part becomes the new turn/auxiliary lane
                y0, y1 = b0.meta.get("yellow", False), b1.meta.get("yellow", False)
                outer_is_low = (b0.kind == "curb") or (y1 and not y0)
                wt = 3.5
                vb = f"split{b0.id}_{b1.id}"
                pside = -1 if b0.kind == "curb" else (1 if b1.kind == "curb" else 0)
                pw = park_w.get((int(stretch[k]), pside)) if pside else None
                if pw and 1.6 < pw < 3.2 and w - pw >= 2.6:
                    # this road side has parking marks elsewhere in the block: parking lane at the curb
                    vb = f"park{b0.id}_{b1.id}"
                    if pside < 0:
                        lanes_here.append(dict(d0=d0, d1=d0 + pw, b0=b0.id, b1=vb, kind="parking", unmarked=True))
                        lanes_here.append(dict(d0=d0 + pw, d1=d1, b0=vb, b1=b1.id, kind="lane", unmarked=False))
                    else:
                        lanes_here.append(dict(d0=d0, d1=d1 - pw, b0=b0.id, b1=vb, kind="lane", unmarked=False))
                        lanes_here.append(dict(d0=d1 - pw, d1=d1, b0=vb, b1=b1.id, kind="parking", unmarked=True))
                    continue
                if outer_is_low:
                    dm = d0 + wt
                    lanes_here.append(dict(d0=d0, d1=dm, b0=b0.id, b1=vb, kind="lane", unmarked=False))
                    lanes_here.append(dict(d0=dm, d1=d1, b0=vb, b1=b1.id, kind="lane", unmarked=False))
                else:
                    dm = d1 - wt
                    lanes_here.append(dict(d0=d0, d1=dm, b0=b0.id, b1=vb, kind="lane", unmarked=False))
                    lanes_here.append(dict(d0=dm, d1=d1, b0=vb, b1=b1.id, kind="lane", unmarked=False))
                continue
            lanes_here.append(dict(d0=d0, d1=d1, b0=b0.id, b1=b1.id, kind=kind, unmarked=False))
        dv = divider[k]
        for ln in lanes_here:
            c = (ln["d0"] + ln["d1"]) / 2
            ln["dir"] = (1 if c < dv else -1) if np.isfinite(dv) else 1
            ln["m0"] = Bmap[ln["b0"]].mark_at(s) if ln["b0"] in Bmap else "NONE"
            ln["m1"] = Bmap[ln["b1"]].mark_at(s) if ln["b1"] in Bmap else "NONE"
            for key in ("m0", "m1"):
                if ln[key] == "VIRTUAL":
                    ln[key] = "NONE"
            if ln["kind"] == "parking":
                ln["dir"] = 1 if c < (dv if np.isfinite(dv) else 0) else -1
            ln["s"] = s
        cells.append(lanes_here)
    # stretches with no painted line at all (parking lots / aisles): one corridor lane along the path
    if corridor:
        painted = np.zeros(len(s_grid), bool)
        for k, seq in enumerate(sections):
            if seq:
                painted[k] = any(b.kind == "line" for d, b in seq)
        for st in np.unique(stretch):
            ii = np.flatnonzero(stretch == st)
            if not painted[ii].any():
                for k in ii:
                    if sections[k] is not None:
                        cells[k] = []
    # unmarked areas (parking lots / aisles) on the driven route: corridor lane along the path
    if corridor:
        empty = np.array([len(c) == 0 and sections[k] is not None for k, c in enumerate(cells)])
        lab, n = ndimage.label(empty)
        for r in range(1, n + 1):
            ks = np.flatnonzero(lab == r)
            if len(ks) * STEP < 6.0:
                continue
            for k in ks:
                cells[k] = [dict(d0=-1.6, d1=1.6, b0="corridorR", b1="corridorL", kind="lane", unmarked=True,
                                 dir=1, m0="NONE", m1="NONE", s=s_grid[k])]
    # group rows -> segments
    open_runs, segs = {}, []
    for k, lanes_here in enumerate(cells):
        now = {(l["b0"], l["b1"], l["m0"], l["m1"], l["dir"], l["kind"]): l for l in lanes_here}
        for key in list(open_runs):
            if key not in now:
                segs.append(open_runs.pop(key))
        for key, l in now.items():
            open_runs.setdefault(key, dict(key=key, rows=[])).setdefault("rows", []).append(l)
    segs += list(open_runs.values())
    segs.sort(key=lambda r: r["rows"][0]["s"])
    keep = []
    for r in segs:
        if len(r["rows"]) * STEP < 2.0:
            host = next((q for q in keep[::-1] if q["key"][:2] == r["key"][:2] and q["key"][4:] == r["key"][4:]
                         and abs(q["rows"][-1]["s"] - r["rows"][0]["s"]) <= STEP * 1.5), None)
            if host:
                host["rows"] += r["rows"]
                continue
            if len(r["rows"]) * STEP < 1.0:
                continue
        keep.append(r)
    lanes = []
    for r in keep:
        rows = sorted(r["rows"], key=lambda x: x["s"])
        if len(rows) < 3:
            continue
        ss = np.array([x["s"] for x in rows])
        d0 = np.array([x["d0"] for x in rows])
        d1 = np.array([x["d1"] for x in rows])
        if len(ss) > 7:
            d0 = ndimage.uniform_filter1d(d0, 5, mode="nearest")
            d1 = ndimage.uniform_filter1d(d1, 5, mode="nearest")
        # extend half a step both ends -> consecutive segments share their end cross-section
        def ext(v):
            a = v[0] - (v[1] - v[0]) / 2 if len(v) > 1 else v[0]
            b = v[-1] + (v[-1] - v[-2]) / 2 if len(v) > 1 else v[-1]
            return np.r_[a, v, b]
        ss = np.r_[ss[0] - STEP / 2, ss, ss[-1] + STEP / 2]
        d0, d1 = ext(d0), ext(d1)
        right_xy, left_xy = ref.to_world(ss, d0), ref.to_world(ss, d1)
        dirn = r["key"][4]
        lmark, rmark = rows[len(rows) // 2]["m1"], rows[len(rows) // 2]["m0"]
        if dirn < 0:
            left_xy, right_xy = right_xy[::-1], left_xy[::-1]
            lmark, rmark = rmark, lmark
        lanes.append(dict(road=road, lane_type="PARKING" if r["key"][5] == "parking" else "VEHICLE",
                          dir=dirn, left_boundary=left_xy, right_boundary=right_xy,
                          centerline=(left_xy + right_xy) / 2, left_mark_type=lmark, right_mark_type=rmark,
                          is_intersection=False, unmarked=bool(rows[0]["unmarked"]),
                          s_range=[float(ss[0]), float(ss[-1])], mean_d=float(np.mean((d0 + d1) / 2)),
                          width=float(np.median(d1 - d0)), bnd_keys=[str(r["key"][0]), str(r["key"][1])],
                          predecessors=[], successors=[], left_neighbor_id=None, right_neighbor_id=None))
    return lanes, divider, s_grid


Bmap = {}


# ================================================================ intersections / arms
def find_zones(ref, xws, sls):
    hd = ref.heading
    feats = sorted([(x["route_s"], "xw", x) for x in xws] + [(x["route_s"], "sl", x) for x in sls], key=lambda f: f[0])
    clusters = []
    for f in feats:
        if clusters and f[0] - clusters[-1][-1][0] < 14:
            clusters[-1].append(f)
        else:
            clusters.append([f])
    zones = []
    for cl in clusters:
        ss = [f[0] for f in cl]
        s_mid = np.mean(ss)
        i0 = int(np.clip((s_mid - 15) / ref.ds, 0, len(hd) - 1))
        i1 = int(np.clip((s_mid + 15) / ref.ds, 0, len(hd) - 1))
        turn = abs(np.degrees(hd[i1] - hd[i0]))
        arm = any(f[1] == "xw" and abs(f[2]["route_d"]) > 7 for f in cl)
        n_on = sum(f[1] == "xw" and abs(f[2]["route_d"]) <= 7 for f in cl)
        if not (turn > 30 or arm or n_on >= 2):
            continue
        za, zb = min(ss) - 2.0, max(ss) + 2.0
        if turn > 30:
            ii = np.arange(int(max(za - 25, 0) / ref.ds), int(min(zb + 25, ref.L) / ref.ds))
            curv = np.abs(np.gradient(hd[ii])) / ref.ds
            bend = ii[curv > 0.02]
            if len(bend):
                za, zb = min(za, bend[0] * ref.ds), max(zb, bend[-1] * ref.ds)
        zones.append(dict(za=float(za), zb=float(zb), turn_deg=float(turn), feats=cl))
    zones.sort(key=lambda z: z["za"])
    mz = []
    for z in zones:
        if mz and z["za"] <= mz[-1]["zb"] + 3:
            mz[-1]["zb"] = max(mz[-1]["zb"], z["zb"])
            mz[-1]["feats"] += z["feats"]
            mz[-1]["turn_deg"] = max(mz[-1]["turn_deg"], z["turn_deg"])
        else:
            mz.append(z)
    return mz


def observed_fraction(refl, g, p0, axis, length=18.0, half_w=2.5):
    ts = np.arange(2, length, 0.5)
    ws = np.arange(-half_w, half_w + 0.01, 0.5)
    n = np.array([-axis[1], axis[0]])
    pts = p0[None, None] + ts[:, None, None] * axis[None, None] + ws[None, :, None] * n[None, None]
    c = ((pts[..., 0] - g["x0"]) / g["res_hi"]).astype(int)
    r = ((pts[..., 1] - g["y0"]) / g["res_hi"]).astype(int)
    ok = (c >= 0) & (c < refl.shape[1]) & (r >= 0) & (r < refl.shape[0])
    v = np.zeros(c.shape, bool)
    v[ok] = np.isfinite(refl[r[ok], c[ok]])
    return v.mean()


def find_arms(zone, ref, xws, refl, g):
    """arm axes for one intersection zone: from arm crosswalks and straight continuations at corners."""
    za, zb = zone["za"], zone["zb"]
    center = ref.to_world(np.array([(za + zb) / 2]), np.array([0.0]))[0]
    arms = []
    for s_f, k, x in zone["feats"]:
        if k != "xw" or abs(x["route_d"]) <= 7:
            continue
        e1, e2 = np.array(x["edge1"])[:, :2], np.array(x["edge2"])[:, :2]
        c = (e1.mean(0) + e2.mean(0)) / 2
        walk = e1[1] - e1[0]
        walk /= np.linalg.norm(walk)
        axis = np.array([-walk[1], walk[0]])
        if np.dot(axis, c - center) < 0:
            axis = -axis
        arms.append(dict(origin=c - axis * (np.linalg.norm(e1[0] - e2[0]) / 2 + 1.0), axis=axis, src=f"crosswalk {x['id']}"))
    if zone["turn_deg"] > 30:
        pin = ref.to_world(np.array([za]), np.array([0.0]))[0]
        hin = ref.t[int(np.clip(za / ref.ds, 0, len(ref.t) - 1))]
        pout = ref.to_world(np.array([zb]), np.array([0.0]))[0]
        hout = ref.t[int(np.clip(zb / ref.ds, 0, len(ref.t) - 1))]
        # continuation of the incoming road beyond the corner, and of the outgoing road behind it
        for p, axis, name in ((pout, hin, "straight-on from incoming"), (pin, -hout, "behind outgoing")):
            # origin: project the corner so the arm starts at the far side of the intersection
            o = center + axis * 8.0
            if observed_fraction(refl, g, o, axis) > 0.55:
                arms.append(dict(origin=o, axis=axis, src=name))
    # de-duplicate (same direction, close origins)
    out = []
    for a in arms:
        if any(np.dot(a["axis"], b["axis"]) > 0.94 and np.linalg.norm(a["origin"] - b["origin"]) < 8 for b in out):
            continue
        out.append(a)
    return out


def extract_arm(arm, g, paint, refl, length=32.0):
    """run line + curb extraction on a short straight reference along the arm."""
    o, ax = arm["origin"], arm["axis"]
    ref = RefLine(polyline=np.stack([o + ax * t for t in np.linspace(0, length, 50)]))
    P, dvals = sample_strip(paint, g, 0.05, ref, d_max=12.0)
    P = np.nan_to_num(P)
    cy = np.load(os.path.join(BEV, "cam_yellow.npy"), mmap_mode="r")
    Y, _ = sample_strip(np.asarray(cy, np.float32), g, 0.05, ref, d_max=12.0)
    R = LN.line_response(P)
    C = LN.coverage(R)
    raw = LN.track_peaks(C, dvals, min_len_m=4.0)
    tracks = []
    for t in raw:
        tr = LN.refine(t, R, dvals)
        if tr is None:
            continue
        runs = [r for r in LN.classify_runs(tr, R, Y, dvals, P) if r["pattern"] != "none"]
        if runs:
            tracks.append(dict(id=len(tracks), s=tr["s"].tolist(), d=tr["d"].tolist(), runs=runs,
                               xy=ref.to_world(tr["s"], tr["d"]).tolist()))
    H, G = CB.height_strips(ref, g, d_max=12.0)
    curbs = CB.extract_curbs(G, H, ref, min_len=3.0)
    return ref, P, dvals, tracks, curbs


def leg_lanes(lanes, ids, kind, at_start):
    """lanes of a leg that touch the intersection (no successor/predecessor yet)."""
    out = []
    for i in ids:
        l = lanes[i]
        if l["lane_type"] != "VEHICLE" or l["is_intersection"]:
            continue
        if kind == "in" and not l["successors"]:
            out.append(i)
        if kind == "out" and not l["predecessors"]:
            out.append(i)
    return out


def road_level_mask(g):
    """0.1 m mask of observed surface at road level (excludes raised sidewalks, grass berms, kerbs)."""
    h = np.load(os.path.join(BEV, "height.npy"))
    gz = np.load(os.path.join(BEV, "ground_z.npy"))
    H, W = h.shape
    gzu = cv2.resize(np.nan_to_num(gz, nan=0).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    m = np.isfinite(h) & (h - gzu < 0.06)
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def clip_to_road(poly, g, mask, res=0.1):
    """intersection polygon = convex hull of its features clipped to the road-level surface."""
    try:
        q = np.stack([(poly[:, 0] - g["x0"]) / res, (poly[:, 1] - g["y0"]) / res], 1)
        c0, r0 = np.floor(q.min(0)).astype(int) - 2
        c1, r1 = np.ceil(q.max(0)).astype(int) + 2
        c0, r0 = max(c0, 0), max(r0, 0)
        sub = mask[r0:r1, c0:c1].copy()
        hull = np.zeros_like(sub)
        cv2.fillPoly(hull, [(q - [c0, r0]).round().astype(np.int32)], 1)
        m = (sub & hull).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return poly
        cbig = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(cbig) < 0.5 * hull.sum():
            return poly           # clipping removed too much -> keep the hull
        cbig = cv2.approxPolyDP(cbig, 3, True)[:, 0, :].astype(float)
        return np.stack([g["x0"] + (cbig[:, 0] + c0 + 0.5) * res, g["y0"] + (cbig[:, 1] + r0 + 0.5) * res], 1)
    except Exception:
        return poly


# ================================================================ main
def main():
    poses = s2.load_poses()
    ref = RefLine(poses)
    g = grid()
    paint = np.load(os.path.join(BEV, "paint.npy")).astype(np.float32)
    refl = np.load(os.path.join(BEV, "refl.npy"), mmap_mode="r")
    lines = json.load(open(os.path.join(OUT, "tracks_lines.json")))["tracks"]
    curbs = json.load(open(os.path.join(OUT, "tracks_curbs.json")))["tracks"]
    xws = json.load(open(os.path.join(OUT, "crosswalks.json")))
    sls = json.load(open(os.path.join(OUT, "stoplines.json")))
    P = np.nan_to_num(np.load(os.path.join(OUT, "strip_paint.npy")).astype(np.float32))
    dvals = np.arange(P.shape[1]) * 0.05 - (P.shape[1] - 1) * 0.05 / 2

    road_mask = road_level_mask(g)
    zones = find_zones(ref, xws, sls)
    print("zones:", [(round(z["za"]), round(z["zb"]), round(z["turn_deg"])) for z in zones])

    # ---------------- route boundaries
    B = []
    for it in link_items(line_items_from_tracks(lines)):
        B.append(Boundary("line", it["xy"], it["marks"], ref, dict(src=it["src"], bridges=it.get("bridges", []),
                                                                  yellow=it["yellow"])))
    for c in bridge_curbs(curbs, ref, zones):
        B.append(Boundary("curb", c["xy"], c["marks"], ref, dict(side=c["side"], bridged=c["bridged"])))
    curbB = [b for b in B if b.kind == "curb"]

    def curb_d(side, s):
        c = [b.d_at(s) for b in curbB if b.active(s) and b.meta["side"] == ("left" if side > 0 else "right")]
        c = [d for d in c if d * side > 0]
        return (min(c) if side > 0 else max(c)) if c else np.nan

    for pk in parking_boundaries(P, dvals, zones, curb_d):
        xy = ref.to_world(pk["s"], pk["d"])
        B.append(Boundary("parking", xy, ["NONE"] * len(xy), ref, dict(ticks=pk["n"])))
    for b in B:
        Bmap[b.id] = b
    print("route boundaries:", {k: sum(b.kind == k for b in B) for k in ("line", "curb", "parking")})

    lanes, divider, s_grid = build_lanes(ref, B, zones, P, dvals, road="route", corridor=True)
    for l in lanes:
        l["direction"] = "with_route" if l["dir"] > 0 else "against_route"

    # ---------------- arms
    allB = list(B)
    arm_info = []
    for zi, z in enumerate(zones):
        for arm in find_arms(z, ref, xws, refl, g):
            aref, aP, adv, atr, acu = extract_arm(arm, g, paint, refl)
            AB = []
            for it in link_items(line_items_from_tracks(atr)):
                AB.append(Boundary("line", it["xy"], it["marks"], aref, dict(src=[], yellow=it["yellow"]), road=f"arm{zi}"))
            for c in acu:
                AB.append(Boundary("curb", np.array(c["xy"]), ["NONE"] * len(c["xy"]), aref, dict(side=c["side"], bridged=c["bridged"]), road=f"arm{zi}"))
            for b in AB:
                Bmap[b.id] = b
            # mask the part of the arm that lies inside the intersection (before the crosswalk)
            al, _, _ = build_lanes(aref, AB, [dict(za=-1, zb=1.5)], aP, adv, road=f"arm{zi}_{len(arm_info)}", s_min=1.5)
            # keep only lanes that start near the intersection end of the arm
            al = [l for l in al if l["s_range"][0] < 8.0 and l["s_range"][1] - l["s_range"][0] > 3]
            for l in al:
                l["direction"] = "outbound_arm" if l["dir"] > 0 else "inbound_arm"
                l["arm"] = len(arm_info)
                l["zone"] = zi
            arm_info.append(dict(zone=zi, origin=arm["origin"].tolist(), axis=arm["axis"].tolist(), src=arm["src"],
                                 n_lines=len(atr), n_curbs=len(acu), n_lanes=len(al)))
            allB += AB
            lanes += al
    print("arms:", [(a["zone"], a["src"], a["n_lanes"]) for a in arm_info])

    for i, l in enumerate(lanes):
        l["id"] = i

    # ---------------- topology inside roads (continuation, split, merge)
    def within(q, l, r, tol=0.6):
        v = r - l
        t = np.dot(q - l, v) / max(np.dot(v, v), 1e-9)
        if t < -0.05 or t > 1.05:
            return False
        return np.linalg.norm(l + np.clip(t, 0, 1) * v - q) < tol

    for a in lanes:
        ha1 = heading_at(a["centerline"], True)
        al, ar, ac = a["left_boundary"][-1], a["right_boundary"][-1], a["centerline"][-1]
        for b in lanes:
            if a is b or a["lane_type"] != b["lane_type"] or a["road"] != b["road"] or a["dir"] != b["dir"]:
                continue
            if np.dot(ha1, heading_at(b["centerline"], False)) < 0.85:
                continue
            bl, br, bc = b["left_boundary"][0], b["right_boundary"][0], b["centerline"][0]
            if np.linalg.norm(bc - ac) > 4.0:
                continue
            if within(bc, al, ar) or within(ac, bl, br):
                a["successors"].append(b["id"])
                b["predecessors"].append(a["id"])
    for a in lanes:
        for b in lanes:
            if a is b or a["dir"] != b["dir"] or a["road"] != b["road"]:
                continue
            ov = min(a["s_range"][1], b["s_range"][1]) - max(a["s_range"][0], b["s_range"][0])
            if ov >= 2 and a["bnd_keys"][1] == b["bnd_keys"][0]:
                if a["dir"] > 0:
                    a["left_neighbor_id"], b["right_neighbor_id"] = b["id"], a["id"]
                else:
                    a["right_neighbor_id"], b["left_neighbor_id"] = b["id"], a["id"]
    # loop closure of the route (end of drive returns to the start)
    for a in lanes:
        if a["successors"] or a["road"] != "route" or a["s_range"][1] < ref.L - 15:
            continue
        pa1, ha1 = a["centerline"][-1], heading_at(a["centerline"], True)
        for b in lanes:
            if b is a or b["predecessors"] or a["road"] != b["road"] or b["s_range"][0] > 15:
                continue
            if np.linalg.norm(b["centerline"][0] - pa1) < 3.0 and np.dot(ha1, heading_at(b["centerline"], False)) > 0.8:
                a["successors"].append(b["id"])
                b["predecessors"].append(a["id"])
                break

    # bridge the wrap-around gap (drive ends a few metres before where it started)
    for a in [l for l in lanes if l["road"] == "route" and not l["successors"] and l["s_range"][1] > ref.L - 15]:
        pa1, ha1 = a["centerline"][-1], heading_at(a["centerline"], True)
        for b in [l for l in lanes if l["road"] == "route" and not l["predecessors"] and l["s_range"][0] < 15]:
            pb0, hb0 = b["centerline"][0], heading_at(b["centerline"], False)
            gap = np.linalg.norm(pb0 - pa1)
            if 0.5 < gap < 12 and np.dot(ha1, hb0) > 0.5 and np.dot(pb0 - pa1, ha1) > 0:
                c = bezier(pa1, ha1, pb0, hb0)
                w0 = np.linalg.norm(a["left_boundary"][-1] - a["right_boundary"][-1])
                w1 = np.linalg.norm(b["left_boundary"][0] - b["right_boundary"][0])
                wv = np.linspace(w0, w1, len(c))
                lb, rb = offset_polyline(c, wv / 2), offset_polyline(c, -wv / 2)
                lb[0], rb[0], lb[-1], rb[-1] = a["left_boundary"][-1], a["right_boundary"][-1], b["left_boundary"][0], b["right_boundary"][0]
                nid = len(lanes)
                lanes.append(dict(id=nid, road="route", lane_type="VEHICLE", dir=1, direction="with_route",
                                  left_boundary=lb, right_boundary=rb, centerline=c, left_mark_type="NONE",
                                  right_mark_type="NONE", is_intersection=False, unmarked=True, s_range=[ref.L, ref.L],
                                  mean_d=0.0, width=float(np.mean(wv)), bnd_keys=["", ""], predecessors=[a["id"]],
                                  successors=[b["id"]], left_neighbor_id=None, right_neighbor_id=None, note="loop wrap bridge"))
                a["successors"].append(nid)
                b["predecessors"].append(nid)
                break
    # drop orphan fragments (short, no links) produced by boundary flicker
    def plen(c):
        return float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum())
    drop = {l["id"] for l in lanes if l["lane_type"] == "VEHICLE" and not l["predecessors"] and not l["successors"]
            and plen(l["centerline"]) < 6.0 and not l.get("arm") is not None}
    if drop:
        keep_l = [l for l in lanes if l["id"] not in drop]
        remap = {l["id"]: i for i, l in enumerate(keep_l)}
        for l in keep_l:
            l["id"] = remap[l["id"]]
            l["predecessors"] = [remap[i] for i in l["predecessors"] if i in remap]
            l["successors"] = [remap[i] for i in l["successors"] if i in remap]
            for nb in ("left_neighbor_id", "right_neighbor_id"):
                l[nb] = remap.get(l[nb]) if l[nb] is not None else None
        lanes = keep_l
        print("dropped orphan fragments:", len(drop))

    # ---------------- intersections: legs, movements, connectors, polygon
    intersections = []
    for zi, z in enumerate(zones):
        za, zb = z["za"], z["zb"]
        # legs: route-in (s < za), route-out (s > zb), arms
        legs = []
        rin = [l["id"] for l in lanes if l["road"] == "route" and za - 25 < l["s_range"][1] <= za + 3]
        rout = [l["id"] for l in lanes if l["road"] == "route" and zb - 3 <= l["s_range"][0] < zb + 25]
        hin = ref.t[int(np.clip(za / ref.ds, 0, len(ref.t) - 1))]
        hout = ref.t[int(np.clip(zb / ref.ds, 0, len(ref.t) - 1))]
        legs.append(dict(name="route_in", axis=-hin,
                         inbound=[i for i in rin if lanes[i]["dir"] > 0], outbound=[i for i in rin if lanes[i]["dir"] < 0]))
        legs.append(dict(name="route_out", axis=hout,
                         inbound=[i for i in rout if lanes[i]["dir"] < 0], outbound=[i for i in rout if lanes[i]["dir"] > 0]))
        for ai, a in enumerate(arm_info):
            if a["zone"] != zi:
                continue
            al = [l["id"] for l in lanes if l.get("arm") == ai]
            legs.append(dict(name=f"arm {ai} ({a['src']})", axis=np.array(a["axis"]),
                             inbound=[i for i in al if lanes[i]["dir"] < 0], outbound=[i for i in al if lanes[i]["dir"] > 0]))
        for lg in legs:
            lg["inbound"] = leg_lanes(lanes, lg["inbound"], "in", False)
            lg["outbound"] = leg_lanes(lanes, lg["outbound"], "out", True)
        conn = []

        def lat_left(i, travel, end):
            l = lanes[i]
            p = l["centerline"][-1] if end else l["centerline"][0]
            left = np.array([-travel[1], travel[0]])
            return float(np.dot(p, left))

        for A in legs:
            ins = A["inbound"]
            if not ins:
                continue
            tin = -A["axis"]
            ins = sorted(ins, key=lambda i: -lat_left(i, tin, True))            # left (inner) first
            for Bl in legs:
                if Bl is A or not Bl["outbound"]:
                    continue
                outs = sorted(Bl["outbound"], key=lambda i: -lat_left(i, Bl["axis"], False))
                h_in = heading_at(lanes[ins[0]]["centerline"], True)
                h_out = heading_at(lanes[outs[0]]["centerline"], False)
                ang = np.degrees(np.arctan2(h_in[0] * h_out[1] - h_in[1] * h_out[0], np.dot(h_in, h_out)))
                if abs(ang) > 150:
                    continue
                if abs(ang) <= 30:
                    move = "straight"
                    n = min(len(ins), len(outs))
                    pairs = list(zip(ins[::-1][:n], outs[::-1][:n]))        # anchored at the curb side
                elif ang > 0:
                    move, pairs = "left", [(ins[0], outs[0])]
                else:
                    move, pairs = "right", [(ins[-1], outs[-1])]
                for ia, ob in pairs:
                    a, b = lanes[ia], lanes[ob]
                    p0, h0 = a["centerline"][-1], heading_at(a["centerline"], True)
                    p1, h1 = b["centerline"][0], heading_at(b["centerline"], False)
                    c = bezier(p0, h0, p1, h1)
                    w0 = np.linalg.norm(a["left_boundary"][-1] - a["right_boundary"][-1])
                    w1 = np.linalg.norm(b["left_boundary"][0] - b["right_boundary"][0])
                    wv = np.linspace(w0, w1, len(c))
                    lb, rb = offset_polyline(c, wv / 2), offset_polyline(c, -wv / 2)
                    lb[0], rb[0] = a["left_boundary"][-1], a["right_boundary"][-1]
                    lb[-1], rb[-1] = b["left_boundary"][0], b["right_boundary"][0]
                    cid = len(lanes)
                    lanes.append(dict(id=cid, road=f"intersection{zi}", lane_type="VEHICLE", dir=0,
                                      direction=f"turn_{move}" if move != "straight" else "straight",
                                      left_boundary=lb, right_boundary=rb, centerline=c, left_mark_type="NONE",
                                      right_mark_type="NONE", is_intersection=True, unmarked=True,
                                      s_range=[za, zb], mean_d=float("nan"), width=float(np.mean(wv)),
                                      bnd_keys=["", ""], predecessors=[ia], successors=[ob],
                                      left_neighbor_id=None, right_neighbor_id=None, intersection_id=zi))
                    a["successors"].append(cid)
                    b["predecessors"].append(cid)
                    conn.append(cid)
        # polygon: crosswalks + stop lines + connector end cross-sections + nearby curb ends
        pts = []
        for s_f, k, f in z["feats"]:
            pts += [p[:2] for p in (f["edge1"] + f["edge2"] if k == "xw" else f["points"])]
        for cid in conn:
            l = lanes[cid]
            pts += [l["left_boundary"][0], l["right_boundary"][0], l["left_boundary"][-1], l["right_boundary"][-1]]
        for lg in legs:
            for i in lg["inbound"] + lg["outbound"]:
                l = lanes[i]
                e = -1 if i in lg["inbound"] else 0
                pts += [l["left_boundary"][e], l["right_boundary"][e]]
        pts = np.array(pts, float)
        poly = pts[ConvexHull(pts).vertices] if len(pts) >= 3 else pts
        poly = clip_to_road(poly, g, road_mask)
        intersections.append(dict(id=zi, polygon=poly, lane_ids=conn, route_s=[za, zb], turn_deg=z["turn_deg"],
                                  legs=[dict(name=lg["name"], inbound=lg["inbound"], outbound=lg["outbound"]) for lg in legs],
                                  crosswalk_ids=[f["id"] for s_f, k, f in z["feats"] if k == "xw"],
                                  stop_line_ids=[f["id"] for s_f, k, f in z["feats"] if k == "sl"]))
        print(f"intersection {zi}: legs {[(lg['name'][:12], len(lg['inbound']), len(lg['outbound'])) for lg in legs]} connectors {len(conn)}")

    # ---------------- export
    gz = np.load(os.path.join(BEV, "ground_z.npy"))

    def P3(xy):
        xy = np.asarray(xy, float)[:, :2]
        fx = (xy[:, 0] - g["x0"]) / g["res_z"] - 0.5
        fy = (xy[:, 1] - g["y0"]) / g["res_z"] - 0.5
        z = ndimage.map_coordinates(gz, [fy, fx], order=1, mode="nearest")
        return np.round(np.c_[xy, z], 3).tolist()

    out_lines = []
    for b in allB:
        runs, st = [], 0
        for i in range(1, len(b.marks) + 1):
            if i == len(b.marks) or b.marks[i] != b.marks[st]:
                runs.append((st, i))
                st = i
        for a0, a1 in runs:
            seg = b.xy[max(a0 - 1, 0):a1]
            if len(seg) < 2:
                continue
            mk = b.marks[a0]
            kind = b.kind
            if kind == "curb":
                mt = "VIRTUAL_EDGE" if mk == "VIRTUAL" else "CURB"
            elif kind == "parking":
                mt = "PARKING_EDGE"
            else:
                mt = mk
            out_lines.append(dict(id=len(out_lines), boundary_id=b.id, kind=kind, road=b.road, mark_type=mt,
                                  virtual=(mt in ("NONE", "VIRTUAL_EDGE")), points=P3(seg), source="auto"))
    hd_lanes = [dict(id=l["id"], road=l["road"], lane_type=l["lane_type"], direction=l["direction"],
                     is_intersection=l["is_intersection"], left_mark_type=l["left_mark_type"],
                     right_mark_type=l["right_mark_type"], left_boundary=P3(l["left_boundary"]),
                     right_boundary=P3(l["right_boundary"]), centerline=P3(l["centerline"]),
                     predecessors=sorted(set(l["predecessors"])), successors=sorted(set(l["successors"])),
                     left_neighbor_id=l["left_neighbor_id"], right_neighbor_id=l["right_neighbor_id"],
                     width_m=round(l["width"], 2), unmarked=l["unmarked"], intersection_id=l.get("intersection_id"), note=l.get("note", ""),
                     source="auto") for l in lanes]
    hd = dict(
        meta=dict(recording="20261125_125612",
                  frame="odometry world = Ouster calibration frame (x fwd, y left, z up) of LiDAR scan 0; metres",
                  georeferenced=False, created_by="hdmap_labeling/s5_build_map.py",
                  schema="hdmap_labeling v1 (exports to Argoverse 2 map format, see s6_export.py)",
                  arms=arm_info),
        lane_lines=out_lines, lanes=hd_lanes,
        crosswalks=[dict(id=x["id"], edge1=P3(x["edge1"]), edge2=P3(x["edge2"]), style=x["style"], source="auto") for x in xws],
        stop_lines=[dict(id=x["id"], points=P3(x["points"]), source="auto") for x in sls],
        intersections=[dict(id=i["id"], polygon=P3(i["polygon"]), lane_ids=i["lane_ids"], legs=i["legs"],
                            crosswalk_ids=i["crosswalk_ids"], stop_line_ids=i["stop_line_ids"],
                            route_s=i["route_s"], turn_deg=round(i["turn_deg"], 1), source="auto") for i in intersections])
    json.dump(hd, open(os.path.join(OUT, "hdmap_auto.json"), "w"))
    print("lanes", len(hd_lanes), "(connectors", sum(l["is_intersection"] for l in hd_lanes), ")",
          "lines", len(out_lines), "crosswalks", len(xws), "stop lines", len(sls), "intersections", len(intersections))


if __name__ == "__main__":
    main()
