"""Propagate manual edits (curbs, crosswalks, intersection layout) into the rest of the map.

Reads output/hdmap_edit.json (what the review tool saves) and writes output/hdmap_refined.json:

1. crosswalks: edge1/edge2 made the long sides (walking direction) when they were drawn the short way.
2. two-way split: an unmarked single lane that sits between two curbs 5.6-9 m apart becomes one lane per
   direction (right-hand traffic) along that stretch, with a 10 m taper where it starts.
3. arm lanes: side streets get lanes from (a) a pair of parallel free curbs with an optional centre line,
   or (b) a crosswalk that no lane crosses, used as a short stub.
4. intersections: all connector lanes are rebuilt from the legs (lane ends around each intersection):
   straight / left / right movements, each boundary a circular-arc-like cubic between the lane-end
   boundary points, so connectors are smooth, keep their width, and line up exactly with the lanes.
5. intersection polygons follow the curbs: lane mouths joined by the curb returns between them.
6. lane mark types refreshed for hand-drawn lanes; crosswalk / stop-line membership updated.

Usage:  python3 s9_refine.py [in.json] [out.json]
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from matplotlib.path import Path
from scipy import ndimage
from scipy.spatial import ConvexHull

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT  # noqa: E402

BEV = os.path.join(OUT, "bev")
G = json.load(open(os.path.join(BEV, "grid.json")))
GZ = np.load(os.path.join(BEV, "ground_z.npy"))
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s)


# ------------------------------------------------------------------ geometry helpers
def P3(xy):
    xy = np.asarray(xy, float)[:, :2]
    fx = (xy[:, 0] - G["x0"]) / G["res_z"] - 0.5
    fy = (xy[:, 1] - G["y0"]) / G["res_z"] - 0.5
    z = ndimage.map_coordinates(GZ, [fy, fx], order=1, mode="nearest")
    return np.round(np.c_[xy, z], 3).tolist()


def xy(a):
    return np.asarray(a, float)[:, :2]


def cum(c):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]


def plen(c):
    return float(cum(xy(c))[-1])


def resample(c, step=0.5, n=None):
    c = xy(c)
    s = cum(c)
    if n is None:
        n = max(2, int(np.ceil(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.c_[np.interp(t, s, c[:, 0]), np.interp(t, s, c[:, 1])]


def end_heading(c, at_end, dist=3.0):
    c = xy(c)
    s = cum(c)
    if at_end:
        i = int(np.clip(np.searchsorted(s, s[-1] - dist), 0, len(c) - 2))
        v = c[-1] - c[i]
    else:
        i = int(np.clip(np.searchsorted(s, dist), 1, len(c) - 1))
        v = c[i] - c[0]
    return v / max(np.linalg.norm(v), 1e-9)


def unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def left_of(t):
    return np.array([-t[1], t[0]])


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def pt_poly(P, Q):
    """distance from points P (k,2) to polyline Q (m,2); returns dist, foot point, unit tangent."""
    P = np.atleast_2d(P)
    A, B = Q[:-1], Q[1:]
    AB = B - A
    L2 = np.maximum((AB ** 2).sum(1), 1e-12)
    t = np.clip(((P[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0, 1)
    F = A[None] + t[..., None] * AB[None]
    d = np.linalg.norm(P[:, None] - F, axis=2)
    j = d.argmin(1)
    k = np.arange(len(P))
    return d[k, j], F[k, j], AB[j] / np.sqrt(L2[j])[:, None]


def crosses(Pa, Pb, skip_a=0.0):
    """does polyline Pa cross polyline Pb (ignoring the first/last skip_a metres of Pa)?"""
    if skip_a > 0:
        s = cum(Pa)
        keep = (s >= skip_a) & (s <= s[-1] - skip_a)
        if keep.sum() < 2:
            return False
        Pa = Pa[keep]
    A0, A1, B0, B1 = Pa[:-1], Pa[1:], Pb[:-1], Pb[1:]
    r, s_ = A1 - A0, B1 - B0
    rxs = r[:, None, 0] * s_[None, :, 1] - r[:, None, 1] * s_[None, :, 0]
    qp = B0[None] - A0[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (qp[..., 0] * s_[None, :, 1] - qp[..., 1] * s_[None, :, 0]) / rxs
        u = (qp[..., 0] * r[:, None, 1] - qp[..., 1] * r[:, None, 0]) / rxs
    return bool(((np.abs(rxs) > 1e-12) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)).any())


def ray_hit(p, d, SA, SB, tmax):
    e = SB - SA
    den = d[0] * e[:, 1] - d[1] * e[:, 0]
    w = SA - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / den
        u = (w[:, 0] * d[1] - w[:, 1] * d[0]) / den
    ok = (np.abs(den) > 1e-9) & (t > 0.05) & (t <= tmax) & (u >= 0) & (u <= 1)
    return float(t[ok].min()) if ok.any() else np.inf


def arc_cubic(p0, h0, p1, h1, n, scale=1.0):
    """cubic Bezier p0->p1 leaving along h0 and arriving along h1. For a turn the handles come from
    the heading-ray corner so the curve is close to a circular arc; for (near) straight it is an S-curve."""
    p0, p1, h0, h1 = (np.asarray(v, float) for v in (p0, p1, h0, h1))
    chord = np.linalg.norm(p1 - p0)
    ang = abs(np.arctan2(cross2(h0, h1), np.dot(h0, h1)))
    k0 = k1 = chord / 3.0
    if ang > np.radians(20):
        A = np.array([h0, h1]).T      # p0 + t h0 = p1 - u h1 = corner
        if abs(np.linalg.det(A)) > 1e-6:
            t, u = np.linalg.solve(A, p1 - p0)
            if 0.05 * chord < t < 3 * chord and 0.05 * chord < u < 3 * chord:
                f = (4.0 / 3.0) * np.tan(ang / 4) / max(np.tan(ang / 2), 1e-6)   # circular-arc handle ratio
                k0, k1 = f * t, f * u
    k0, k1 = k0 * scale, k1 * scale
    tt = np.linspace(0, 1, n)[:, None]
    c0, c1 = p0 + h0 * k0, p1 - h1 * k1
    return (1 - tt) ** 3 * p0 + 3 * (1 - tt) ** 2 * tt * c0 + 3 * (1 - tt) * tt ** 2 * c1 + tt ** 3 * p1


def kink(P):
    """max heading change per metre (deg), same measure as the QA smoothness check."""
    P = xy(P)
    s = cum(P)
    if s[-1] < 2:
        return 0.0
    t = np.arange(0, s[-1], 1.0)
    Q = np.c_[np.interp(t, s, P[:, 0]), np.interp(t, s, P[:, 1])]
    if len(Q) < 4:
        return 0.0
    h = np.arctan2(*np.diff(Q, axis=0).T[::-1])
    dh = np.degrees(np.abs((np.diff(h) + np.pi) % (2 * np.pi) - np.pi))
    return float(dh.max())


def foot(P, q):
    """segment index and foot point of q on polyline P."""
    A, B = P[:-1], P[1:]
    AB = B - A
    t = np.clip(((q - A) * AB).sum(1) / np.maximum((AB ** 2).sum(1), 1e-12), 0, 1)
    F = A + t[:, None] * AB
    j = int(np.linalg.norm(F - q, axis=1).argmin())
    return j, F[j]


def xsec(l, s=None, at_end=True):
    """lane cross-section (left pt, right pt, heading). s = arclength along the centre line, else an end."""
    C = xy(l["centerline"])
    if s is None:
        if at_end:
            return xy(l["left_boundary"])[-1], xy(l["right_boundary"])[-1], end_heading(C, True)
        return xy(l["left_boundary"])[0], xy(l["right_boundary"])[0], end_heading(C, False)
    cs = cum(C)
    q = np.array([np.interp(s, cs, C[:, 0]), np.interp(s, cs, C[:, 1])])
    i = int(np.clip(np.searchsorted(cs, s), 1, len(C) - 1))
    h = unit(C[min(i + 2, len(C) - 1)] - C[max(i - 3, 0)])
    return foot(xy(l["left_boundary"]), q)[1], foot(xy(l["right_boundary"]), q)[1], h


def split_lane(m, l, s):
    """cut lane l at centre-line arclength s; l keeps the upstream piece, returns the new downstream piece."""
    L, R, _ = xsec(l, s)
    C = xy(l["centerline"])
    cs = cum(C)
    q = np.array([np.interp(s, cs, C[:, 0]), np.interp(s, cs, C[:, 1])])
    parts = {}
    for key, F in (("left_boundary", L), ("right_boundary", R), ("centerline", q)):
        P = xy(l[key])
        j, Fp = foot(P, F)
        parts[key] = (np.vstack([P[:j + 1], Fp]), np.vstack([Fp, P[j + 1:]]))
    new = json.loads(json.dumps(l))
    new["id"] = m.next_id("lanes")
    for key, (a, b) in parts.items():
        l[key], new[key] = P3(a), P3(b)
    new["predecessors"] = [l["id"]]
    new["successors"] = l["successors"]
    for sid in l["successors"]:
        o = m.lane(sid)
        if o:
            o["predecessors"] = [new["id"] if x == l["id"] else x for x in o["predecessors"]]
    l["successors"] = [new["id"]]
    new["note"] = (l.get("note") or "").replace(SPLIT_NOTE, "") + SPLIT_NOTE
    m.lanes.append(new)
    return new


def lane_poly(l):
    return np.vstack([xy(l["left_boundary"]), xy(l["right_boundary"])[::-1]])


def simplify(P, tol):
    if len(P) < 3:
        return P
    keep = np.zeros(len(P), bool)
    keep[[0, -1]] = True
    st = [(0, len(P) - 1)]
    while st:
        a, b = st.pop()
        if b <= a + 1:
            continue
        d = pt_poly(P[a + 1:b], P[[a, b]])[0]
        i = int(d.argmax())
        if d[i] > tol:
            keep[a + 1 + i] = True
            st += [(a, a + 1 + i), (a + 1 + i, b)]
    return P[keep]


# ------------------------------------------------------------------ map wrapper
class Map:
    def __init__(self, hd):
        self.hd = hd
        self.lanes = hd["lanes"]

    def lane(self, i):
        for l in self.lanes:
            if l["id"] == i:
                return l
        return None

    def next_id(self, col):
        return max([e["id"] for e in self.hd[col]] + [-1]) + 1

    def curbs(self):
        return [xy(l["points"]) for l in self.hd["lane_lines"] if l["kind"] == "curb" and len(l["points"]) >= 2]

    def lane_paths(self, exclude=()):
        return [(l["id"], Path(lane_poly(l))) for l in self.lanes if not l["is_intersection"] and l["id"] not in exclude]


def frac_in_lanes(pts, paths):
    inside = np.zeros(len(pts), bool)
    for _, p in paths:
        inside |= p.contains_points(pts)
    return float(inside.mean()) if len(pts) else 0.0


# ------------------------------------------------------------------ 1. crosswalk edges
def fix_crosswalks(m):
    for x in m.hd["crosswalks"]:
        e1, e2 = xy(x["edge1"]), xy(x["edge2"])
        along = np.linalg.norm(e1[1] - e1[0])
        across = np.linalg.norm(e2[0] - e1[0])
        if along < 0.6 * across:          # drawn the short way: the long sides are the walking edges
            a, b, c, d = e1[0], e1[1], e2[1], e2[0]
            x["edge1"], x["edge2"] = P3([a, d]), P3([b, c])
            log(f"crosswalk {x['id']}: edges re-oriented along the walking direction ({along:.1f} m -> {across:.1f} m)")


# ------------------------------------------------------------------ 2. two-way split of single lanes between curbs
def intersection_centres(m):
    cs = {}
    for it in m.hd["intersections"]:
        cs[it["id"]] = xy(it["polygon"]).mean(0)
    return cs


def two_way_split(m, centres):
    curbs = m.curbs()
    SA = np.vstack([c[:-1] for c in curbs])
    SB = np.vstack([c[1:] for c in curbs])
    new = []
    for l in list(m.lanes):
        if l["is_intersection"] or l["lane_type"] != "VEHICLE":
            continue
        if l.get("left_neighbor_id") is not None or l.get("right_neighbor_id") is not None:
            continue
        if l["left_mark_type"] not in ("NONE", "UNKNOWN") or l["right_mark_type"] not in ("NONE", "UNKNOWN"):
            continue
        c = resample(l["centerline"], 1.0)
        if len(c) < 15:
            continue
        others = m.lane_paths(exclude=(l["id"],))
        T = np.gradient(c, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N = np.c_[-T[:, 1], T[:, 0]]
        dl = np.array([ray_hit(p, n, SA, SB, 7.5) for p, n in zip(c, N)])
        dr = np.array([ray_hit(p, -n, SA, SB, 7.5) for p, n in zip(c, N)])
        W = dl + dr
        ok = np.isfinite(W) & (W >= 5.6) & (W <= 9.0)
        # the other half of the road must be empty
        for i in np.where(ok)[0]:
            q = np.array([c[i] + N[i] * (dl[i] - 1.0), c[i] - N[i] * (dr[i] - 1.0)])
            if frac_in_lanes(q, others) > 0:
                ok[i] = False
        ok = ndimage.binary_closing(ok, np.ones(5)) & np.isfinite(W)
        lab, n = ndimage.label(ok)
        best = None
        for k in range(1, n + 1):
            idx = np.where(lab == k)[0]
            if len(idx) < 15:
                continue
            touches_end = idx[-1] >= len(c) - 3
            near = min(np.linalg.norm(c[-1] - z) for z in centres.values()) < 35
            if touches_end and near:
                best = idx
        if best is None:
            continue
        Wm = float(np.median(W[best]))
        i0 = int(best[0])
        while i0 < len(c) - 20 and not (np.abs(W[i0:i0 + 6] - Wm) < 0.6).all():   # skip the curved curb ends
            i0 += 1
        i0 = min(i0 + 3, len(c) - 15)
        ii = np.arange(len(c))

        def fill(d):
            v = np.isfinite(d) & (d < 7.4)
            d = np.interp(ii, ii[v], d[v])
            return ndimage.uniform_filter1d(ndimage.median_filter(d, 7), 11)
        dls, drs = fill(dl), fill(dr)
        Lc = c + N * dls[:, None]
        Rc = c - N * drs[:, None]
        Mid = 0.5 * (Lc + Rc)
        # current boundaries sampled at the same stations
        Lo = pt_poly(c, xy(l["left_boundary"]))[1]
        Ro = pt_poly(c, xy(l["right_boundary"]))[1]
        Lo[0], Ro[0] = xy(l["left_boundary"])[0], xy(l["right_boundary"])[0]
        taper = 25
        Ln, Rn = Lo.copy(), Ro.copy()
        for i in range(len(c)):
            if i >= i0:
                w = 1.0
                Ln[i], Rn[i] = Mid[i], Rc[i]
            elif i >= i0 - taper:
                w = (i - (i0 - taper)) / taper
                w = w * w * (3 - 2 * w)          # smoothstep: no kink at either end
                off_m = (dls[i0] - drs[i0]) / 2
                off_r = -drs[i0]
                Ln[i] = (1 - w) * Lo[i] + w * (c[i] + N[i] * off_m)
                Rn[i] = (1 - w) * Ro[i] + w * (c[i] + N[i] * off_r)
        l["left_boundary"], l["right_boundary"] = P3(Ln), P3(Rn)
        l["centerline"] = P3(0.5 * (Ln + Rn))
        l["width_m"] = round(float(np.mean(np.linalg.norm(Ln[i0:] - Rn[i0:], axis=1))), 2)
        nid = m.next_id("lanes") + len(new)
        opp = dict(id=nid, road=l.get("road", "route"), lane_type="VEHICLE", direction="opposite_" + str(l.get("direction")),
                   is_intersection=False, left_mark_type="NONE", right_mark_type="NONE",
                   left_boundary=P3(Mid[i0:][::-1]), right_boundary=P3(Lc[i0:][::-1]),
                   centerline=P3(0.5 * (Mid[i0:] + Lc[i0:])[::-1]), predecessors=[], successors=[],
                   left_neighbor_id=None, right_neighbor_id=None,
                   width_m=round(float(np.mean(np.linalg.norm(Mid[i0:] - Lc[i0:], axis=1))), 2), unmarked=True,
                   intersection_id=None, note="opposite direction, from curbs on both sides (two-way road)", source="refine")
        new.append(opp)
        log(f"lane {l['id']}: road {np.median(W[best]):.1f} m between curbs over {len(c) - i0} m -> two-way, "
            f"lane {l['id']} moved to its right half, new opposite lane {nid}")
    m.lanes.extend(new)
    return [o["id"] for o in new]


# ------------------------------------------------------------------ 3. arm lanes
def strip_frame(origin, u):
    n = left_of(u)
    return lambda P: np.c_[(xy(P) - origin) @ u, (xy(P) - origin) @ n]


def build_arm(m, origin, u, s0, s1, bounds, centre_id, note):
    """bounds: list of (v_of_s callable, mark) sorted by v; lanes between consecutive bounds.
    Lanes right of the divider (lower v) travel +u (outbound), the rest travel -u (inbound)."""
    n = left_of(u)
    ss = np.arange(s0, s1 + 1e-6, 0.5)
    if len(ss) < 3:
        return []
    V = [np.array([bf(s) for s in ss]) for bf, _ in bounds]
    marks = [mk for _, mk in bounds]
    divider = next((k for k, (_, mk) in enumerate(bounds) if mk.startswith("DIVIDER")), None)
    marks = [mk.replace("DIVIDER:", "") for mk in marks]
    pts = [origin + ss[:, None] * u + v[:, None] * n for v in V]
    out = []
    nid = m.next_id("lanes")
    for k in range(len(bounds) - 1):
        lo, hi = pts[k], pts[k + 1]
        outbound = k < divider
        if outbound:
            L, R, Lm, Rm = hi, lo, marks[k + 1], marks[k]
        else:
            L, R, Lm, Rm = lo[::-1], hi[::-1], marks[k], marks[k + 1]
        w = float(np.mean(np.linalg.norm(L - R, axis=1)))
        out.append(dict(id=nid, road=f"arm_I{centre_id}", lane_type="VEHICLE",
                        direction="outbound_arm" if outbound else "inbound_arm", is_intersection=False,
                        left_mark_type=Lm, right_mark_type=Rm, left_boundary=P3(L), right_boundary=P3(R),
                        centerline=P3(0.5 * (L + R)), predecessors=[], successors=[], left_neighbor_id=None,
                        right_neighbor_id=None, width_m=round(w, 2), unmarked=(Lm == "NONE" and Rm == "NONE"),
                        intersection_id=None, note=note, source="refine", _k=k, _out=outbound))
        nid += 1
    # same-direction neighbours share a boundary
    for a in out:
        for b in out:
            if a is b or a["_out"] != b["_out"]:
                continue
            if a["_out"] and b["_k"] == a["_k"] + 1 or (not a["_out"]) and b["_k"] == a["_k"] - 1:
                a["left_neighbor_id"], b["right_neighbor_id"] = b["id"], a["id"]
    for a in out:
        a.pop("_k")
        a.pop("_out")
    m.lanes.extend(out)
    return out


def line_mark(ln):
    return "NONE" if ln["kind"] == "curb" else ln["mark_type"]


def layout_bounds(edges, internal, width_cap=6.0):
    """edges: [(vfun_lo, mark), (vfun_hi, mark)], internal: [(vfun, mark, v_mid)] -> sorted bounds with a divider."""
    lo, hi = edges
    vm_lo, vm_hi = lo[2], hi[2]
    mid = 0.5 * (vm_lo + vm_hi)
    internal = sorted(internal, key=lambda b: b[2])
    yell = [b for b in internal if "YELLOW" in b[1]]
    if yell:
        div = min(yell, key=lambda b: abs(b[2] - mid))
    elif internal and min(abs(b[2] - mid) for b in internal) < 1.5:
        div = min(internal, key=lambda b: abs(b[2] - mid))
    else:
        div = (lambda s, a=lo[0], b=hi[0]: 0.5 * (a(s) + b(s)), "NONE", mid)
        internal = sorted(internal + [div], key=lambda b: b[2])
    allb = [lo] + internal + [hi]
    changed = True
    while changed:                        # drop painted lines that would make a lane narrower than 2.4 m
        changed = False
        for k in range(1, len(allb) - 1):
            if allb[k] is div:
                continue
            if allb[k][2] - allb[k - 1][2] < 2.4 or allb[k + 1][2] - allb[k][2] < 2.4:
                allb.pop(k)
                changed = True
                break
    # split very wide unpainted lanes
    res = []
    for a, b in zip(allb[:-1], allb[1:]):
        res.append(a)
        w = b[2] - a[2]
        nsplit = int(np.clip(round(w / 3.6), 1, 3)) if w > width_cap else 1
        for j in range(1, nsplit):
            f = j / nsplit
            res.append((lambda s, a=a[0], b=b[0], f=f: (1 - f) * a(s) + f * b(s), "NONE", a[2] + f * w))
    res.append(allb[-1])
    out = []
    for b in res:
        mk = b[1]
        if b is div:
            mk = "DIVIDER:" + mk
        out.append((b[0], mk))
    return out


def vfun_of(P, frame):
    sv = frame(P)
    o = np.argsort(sv[:, 0])
    s, v = sv[o, 0], sv[o, 1]
    return lambda q: float(np.interp(q, s, v)), float(np.median(v)), (s.min(), s.max())


def free_boundaries(m, centres):
    lane_b = [xy(l[k]) for l in m.lanes for k in ("left_boundary", "right_boundary") if not l["is_intersection"]]
    out = []
    for ln in m.hd["lane_lines"]:
        P = xy(ln["points"])
        if len(P) < 2 or plen(P) < 4:
            continue
        if min(np.linalg.norm(P.mean(0) - z) for z in centres.values()) > 45:
            continue
        S = resample(P, 0.5)
        dmin = np.min([pt_poly(S, B)[0] for B in lane_b], axis=0)
        if (dmin > 0.75).mean() < 0.7:
            continue
        chord = P[-1] - P[0]
        dev = np.abs(cross2(unit(chord)[None], S - P[0])).max()
        out.append(dict(ln=ln, P=P, u=unit(chord), straight=dev < 0.4, mid=P.mean(0)))
    return out


def arms_from_curbs(m, centres, free):
    made = []
    paths = m.lane_paths()
    curbs = [f for f in free if f["ln"]["kind"] == "curb" and f["straight"]]
    used = set()
    pairs = []
    for i, a in enumerate(curbs):
        for j, b in enumerate(curbs):
            if j <= i or abs(np.dot(a["u"], b["u"])) < 0.97:
                continue
            lat = abs(cross2(a["u"], b["mid"] - a["mid"]))
            if not 5.0 <= lat <= 22.0:
                continue
            sa = (a["P"] - a["mid"]) @ a["u"]
            sb = (b["P"] - a["mid"]) @ a["u"]
            ov = min(sa.max(), sb.max()) - max(sa.min(), sb.min())
            if ov < 4.0:
                continue
            pairs.append((lat, i, j))
    for lat, i, j in sorted(pairs):
        if i in used or j in used:
            continue
        a, b = curbs[i], curbs[j]
        mid = 0.5 * (a["mid"] + b["mid"])
        cid, C = min(centres.items(), key=lambda kv: np.linalg.norm(mid - kv[1]))
        if np.linalg.norm(mid - C) > 40:
            continue
        u = a["u"] if np.dot(a["u"], mid - C) > 0 else -a["u"]
        fr = strip_frame(C, u)
        fa, va, ra = vfun_of(a["P"], fr)
        fb, vb, rb = vfun_of(b["P"], fr)
        s0, s1 = max(ra[0], rb[0]), min(ra[1], rb[1])
        if s1 - s0 < 4:
            continue
        lo, hi = ((fa, "NONE", va), (fb, "NONE", vb)) if va < vb else ((fb, "NONE", vb), (fa, "NONE", va))
        # inside the strip must be empty road
        grid = np.array([C + s * u + v * left_of(u) for s in np.linspace(s0, s1, 8)
                         for v in np.linspace(lo[2] + 1, hi[2] - 1, 4)])
        if frac_in_lanes(grid, paths) > 0.1:
            continue
        internal = []
        for f in free:
            if f["ln"]["kind"] != "line" or abs(np.dot(f["u"], u)) < 0.97:
                continue
            ff, vf, rf = vfun_of(f["P"], fr)
            if lo[2] + 0.8 < vf < hi[2] - 0.8 and min(rf[1], s1) - max(rf[0], s0) > 2:
                internal.append((ff, f["ln"]["mark_type"], vf))
        bounds = layout_bounds((lo, hi), internal)
        lanes = build_arm(m, C, u, s0, s1, bounds, cid,
                          f"arm lanes between curbs {a['ln']['id']} / {b['ln']['id']}")
        used |= {i, j}
        made += lanes
        log(f"I{cid}: arm from curbs {a['ln']['id']} + {b['ln']['id']} ({hi[2] - lo[2]:.1f} m wide, {s1 - s0:.1f} m long"
            f"{', centre line' if internal else ''}) -> lanes {[l['id'] for l in lanes]}")
    return made


def arms_from_crosswalks(m, centres, free, edited_xw):
    made = []
    for x in m.hd["crosswalks"]:
        e1, e2 = xy(x["edge1"]), xy(x["edge2"])
        span = 0.5 * (np.linalg.norm(e1[1] - e1[0]) + np.linalg.norm(e2[1] - e2[0]))
        if span < 6.0:
            continue
        ctr = np.vstack([e1, e2]).mean(0)
        cid, C = min(centres.items(), key=lambda kv: np.linalg.norm(ctr - kv[1]))
        if np.linalg.norm(ctr - C) > 32:
            continue
        poly = np.array([e1[0], e1[1], e2[1], e2[0]])
        cp = Path(poly)
        crossed = False
        for l in m.lanes:
            if l["is_intersection"]:
                continue
            c = resample(l["centerline"], 0.5)
            if cp.contains_points(c).any() or crosses(c, np.vstack([poly, poly[:1]])):
                crossed = True
                break
        if crossed:
            continue
        curbs = [xy(l["points"]) for l in m.hd["lane_lines"] if l["kind"] == "curb"]
        ends_near_curb = sum(min(pt_poly(p[None], cb)[0][0] for cb in curbs) < 3.0 for p in (e1[0], e1[1]))
        if x["id"] not in edited_xw and ends_near_curb == 0:
            continue
        wdir = unit(e1[1] - e1[0])
        u = left_of(wdir)
        if np.dot(u, ctr - C) < 0:
            u = -u
        fr = strip_frame(C, u)
        sv = fr(poly)
        s0 = sv[:, 0].max()                  # approach lanes end at the crosswalk's outer edge, like the other legs
        s1 = s0 + 8.0
        vlo, vhi = sv[:, 1].min(), sv[:, 1].max()
        served = False
        for l in m.lanes:
            if l["is_intersection"]:
                continue
            for p in (xy(l["centerline"])[0], xy(l["centerline"])[-1]):
                sp, vp = fr(p[None])[0]
                if vlo - 0.5 < vp < vhi + 0.5 and s0 - 2.0 < sp < s0 + 20.0:
                    served = True
        if served:
            continue
        paths = m.lane_paths()
        grid = np.array([C + s * u + v * left_of(u) for s in np.linspace(s0, s1, 10)
                         for v in np.linspace(vlo + 0.5, vhi - 0.5, 4)])
        if frac_in_lanes(grid, paths) > 0.05:
            continue
        lo = (lambda s, v=vlo: v, "NONE", vlo)
        hi = (lambda s, v=vhi: v, "NONE", vhi)
        internal = []
        for f in free:
            if abs(np.dot(f["u"], u)) < 0.97:
                continue
            ff, vf, rf = vfun_of(f["P"], fr)
            if min(rf[1], s1) - max(rf[0], s0) < 2:
                continue
            if f["ln"]["kind"] == "curb":       # a real curb along the stub edge replaces the crosswalk end
                if not f["straight"]:
                    continue
                if abs(vf - vlo) < 2.0:
                    lo = (ff, "NONE", vf)
                elif abs(vf - vhi) < 2.0:
                    hi = (ff, "NONE", vf)
            elif vlo + 0.8 < vf < vhi - 0.8:
                internal.append((ff, f["ln"]["mark_type"], vf))
        bounds = layout_bounds((lo, hi), internal)
        lanes = build_arm(m, C, u, s0, s1, bounds, cid,
                          f"arm stub from crosswalk {x['id']} (side street not fully observed - check)")
        made += lanes
        log(f"I{cid}: arm stub from crosswalk {x['id']} ({vhi - vlo:.1f} m wide) -> lanes {[l['id'] for l in lanes]}")
    return made


# ------------------------------------------------------------------ 4. legs + connectors
def find_legs(m, C, cid, all_centres):
    cand = []
    for l in m.lanes:
        if l["is_intersection"] or l["lane_type"] != "VEHICLE":
            continue
        c = xy(l["centerline"])
        if len(c) < 2:
            continue
        for kind, P, h in (("in", c[-1], end_heading(c, True)), ("out", c[0], end_heading(c, False))):
            if kind == "in" and any(not (m.lane(s) or {}).get("is_intersection", True) for s in l["successors"]):
                continue
            if kind == "out" and any(not (m.lane(s) or {}).get("is_intersection", True) for s in l["predecessors"]):
                continue
            d = np.linalg.norm(P - C)
            if d > 32 or min(np.linalg.norm(P - z) for z in all_centres.values()) < d - 1e-6:
                continue
            axis = -h if kind == "in" else h            # pointing away from the intersection
            if np.dot(axis, P - C) < -2.0:
                continue
            cand.append(dict(id=l["id"], kind=kind, P=P, axis=axis))
    legs = []
    for c in sorted(cand, key=lambda c: np.arctan2(c["axis"][1], c["axis"][0])):
        for lg in legs:
            if np.dot(lg["axis"], c["axis"]) > np.cos(np.radians(35)) and np.linalg.norm(lg["P"] - c["P"]) < 20:
                lg["members"].append(c)
                lg["axis"] = unit(lg["axis"] * (len(lg["members"]) - 1) + c["axis"])
                break
        else:
            legs.append(dict(axis=c["axis"], P=c["P"], members=[c]))
    for lg in legs:
        lg["inbound"] = [c["id"] for c in lg["members"] if c["kind"] == "in"]
        lg["outbound"] = [c["id"] for c in lg["members"] if c["kind"] == "out"]
        lg["ang"] = float(np.arctan2(*(np.mean([c["P"] for c in lg["members"]], 0) - C)[::-1]))
    return sorted(legs, key=lambda lg: lg["ang"])


def fillet(p0, h0, p1, h1, frac, step=0.5):
    """straight - circular arc - straight between two lane ends (frac of the largest radius that fits)."""
    A = np.array([h0, h1]).T      # p0 + t h0 = p1 - u h1 = corner
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t, u = np.linalg.solve(A, p1 - p0)
    if t <= 0 or u <= 0:
        return None
    K = p0 + t * h0
    th = abs(np.arctan2(cross2(h0, h1), np.dot(h0, h1)))
    if th < np.radians(25):
        return None
    r = frac * min(t, u) / np.tan(th / 2)
    if r < 5.0:
        return None
    d = r * np.tan(th / 2)
    T0, T1 = K - h0 * d, K + h1 * d
    sgn = np.sign(cross2(h0, h1))
    O = T0 + left_of(h0) * r * sgn
    a0 = np.arctan2(*(T0 - O)[::-1])
    a1 = a0 + sgn * th
    arc = O + r * np.c_[np.cos(np.linspace(a0, a1, max(4, int(r * th / step)))), np.sin(np.linspace(a0, a1, max(4, int(r * th / step))))]
    seg0 = np.linspace(p0, T0, max(2, int(np.linalg.norm(T0 - p0) / step) + 1))
    seg1 = np.linspace(T1, p1, max(2, int(np.linalg.norm(p1 - T1) / step) + 1))
    return np.vstack([seg0[:-1], arc, seg1[1:]])


def offset_path(C, La, Ra, Lb, Rb):
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    N = np.c_[-T[:, 1], T[:, 0]]
    s = cum(C)
    f = (s / s[-1])[:, None]
    w0, w1 = np.linalg.norm(La - Ra), np.linalg.norm(Lb - Rb)
    wv = (1 - f) * w0 + f * w1
    L, R = C + N * wv / 2, C - N * wv / 2
    # pin the ends exactly on the lane ends, blending over the first / last 2 m
    b0 = np.clip(1 - s / 2.0, 0, 1)[:, None]
    b1 = np.clip(1 - (s[-1] - s) / 2.0, 0, 1)[:, None]
    L += b0 * (La - L[0]) + b1 * (Lb - L[-1])
    R += b0 * (Ra - R[0]) + b1 * (Rb - R[-1])
    return L, R


def connector_geometry(La, Ra, Lb, Rb, ca, cb, h0, h1, scale):
    if isinstance(scale, str):            # 'f0.8' -> fillet with 80 % of the largest radius
        C = fillet(ca, h0, cb, h1, float(scale[1:]))
        if C is None:
            return None
        return offset_path(C, La, Ra, Lb, Rb)
    n = max(6, int(np.linalg.norm(cb - ca) / 0.5 * 1.3))
    C = arc_cubic(ca, h0, cb, h1, n, scale)
    L = arc_cubic(La, h0, Lb, h1, n, scale)
    R = arc_cubic(Ra, h0, Rb, h1, n, scale)
    w = np.linalg.norm(L - R, axis=1)
    w0, w1 = np.linalg.norm(La - Ra), np.linalg.norm(Lb - Rb)
    if not (w.min() > 0.6 * min(w0, w1) and w.max() < 1.6 * max(w0, w1) and not crosses(L, R)):
        T = np.gradient(C, axis=0)
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N = np.c_[-T[:, 1], T[:, 0]]
        wv = np.linspace(w0, w1, n)[:, None]
        L, R = C + N * wv / 2, C - N * wv / 2
        L[0], R[0], L[-1], R[-1] = La, Ra, Lb, Rb
    return L, R


def make_connector(m, a, b, move, cid, curbs, sa=None, sb=None):
    """try a few curve shapes; keep the one that crosses no curb and stays smooth (fewest problems first)."""
    La, Ra, h0 = xsec(a, sa, at_end=True)
    Lb, Rb, h1 = xsec(b, sb, at_end=False)
    ca, cb = 0.5 * (La + Ra), 0.5 * (Lb + Rb)
    best = None
    for k, scale in enumerate((1.0, "f0.85", 0.8, 1.25, "f0.65", 0.6, "f0.45", 1.5, "f0.3", 0.45)):
        g = connector_geometry(La, Ra, Lb, Rb, ca, cb, h0, h1, scale)
        if g is None:
            continue
        L, R = g
        C = 0.5 * (L + R)
        c_hits = sum(crosses(C, cb_, skip_a=1.0) for cb_ in curbs)
        b_hits = sum(crosses(B, cb_, skip_a=1.5) for B in (L, R) for cb_ in curbs)
        kk = max(kink(L), kink(R), kink(C))
        score = (c_hits, kk > 16, b_hits, k)
        if best is None or score < best[0]:
            best = (score, L, R, kk)
        if score[:3] == (0, False, 0):
            break
    (c_hits, _, b_hits, _), L, R, kk = best
    C = 0.5 * (L + R)
    lane = dict(id=cid, road=f"intersection{m._cur}", lane_type="VEHICLE",
                direction=f"turn_{move}" if move != "straight" else "straight", is_intersection=True,
                left_mark_type="NONE", right_mark_type="NONE", left_boundary=P3(L), right_boundary=P3(R),
                centerline=P3(C), predecessors=[a["id"]], successors=[b["id"]], left_neighbor_id=None,
                right_neighbor_id=None, width_m=round(float(np.linalg.norm(L - R, axis=1).mean()), 2), unmarked=True,
                intersection_id=m._cur, note="", source="refine")
    return lane, c_hits, b_hits, kk


def order_left_to_right(m, ids, travel, at_end):
    def key(i):
        c = xy(m.lane(i)["centerline"])
        p = c[-1] if at_end else c[0]
        return -float(np.dot(p, left_of(travel)))
    return sorted(ids, key=key)


def rebuild_connectors(m, it, legs, curbs):
    conns, curb_hits, bad = [], 0, []
    for A in legs:
        if not A["inbound"]:
            continue
        tin = -A["axis"]
        ins = order_left_to_right(m, A["inbound"], tin, True)
        for B in legs:
            if B is A or not B["outbound"]:
                continue
            outs = order_left_to_right(m, B["outbound"], B["axis"], False)
            h_in = np.mean([end_heading(m.lane(i)["centerline"], True) for i in ins], 0)
            h_out = np.mean([end_heading(m.lane(i)["centerline"], False) for i in outs], 0)
            ang = np.degrees(np.arctan2(cross2(h_in, h_out), np.dot(h_in, h_out)))
            if abs(ang) > 150:
                continue
            if abs(ang) <= 35:
                move = "straight"
                k = min(len(ins), len(outs))
                pairs = list(zip(ins[::-1][:k], outs[::-1][:k]))
            elif ang > 0:     # left turn from the innermost lane; fall back to the next lane if blocked
                move, pairs = "left", [(i, outs[0]) for i in ins]
            else:
                move, pairs = "right", [(i, outs[-1]) for i in ins[::-1]]
            made_turn = False
            for ia, ob in pairs:
                if move != "straight" and made_turn:
                    break
                cid = m.next_id("lanes")
                c, c_hits, b_hits, kk = make_connector(m, m.lane(ia), m.lane(ob), move, cid, curbs)
                if c_hits:
                    log(f"I{m._cur}: no {move} connector {ia} -> {ob}: any smooth path crosses a curb (draw it by hand if it exists)")
                    continue
                if kk > 16 and move != "straight":
                    bad.append((ia, ob, move, c))
                    made_turn = True
                    continue
                curb_hits += b_hits > 0
                made_turn = True
                m.lanes.append(c)
                m.lane(ia)["successors"].append(cid)
                m.lane(ob)["predecessors"].append(cid)
                conns.append(cid)
    # turns that only fit by merging into / diverging from the lane further along (offset legs, wide corners)
    for ia, ob, move, c0 in bad:
        a, b = m.lane(ia), m.lane(ob)
        done = False
        for d in (4.0, 7.0, 10.0, 13.0, 16.0, 20.0):
            for variant in ("merge", "diverge"):
                La = plen(a["centerline"])
                Lb = plen(b["centerline"])
                if variant == "merge" and Lb < d + 3:
                    continue
                if variant == "diverge" and La < d + 3:
                    continue
                sa = La - d if variant == "diverge" else None
                sb = d if variant == "merge" else None
                c, c_hits, b_hits, kk = make_connector(m, a, b, move, -1, curbs, sa=sa, sb=sb)
                if c_hits or kk > 16:
                    continue
                if variant == "merge":
                    nb = split_lane(m, b, d)                 # b keeps the mouth piece, nb continues
                    c["successors"] = [nb["id"]]
                    nb["predecessors"].append(None)
                    tgt = nb
                    src = a
                else:
                    na = split_lane(m, a, La - d)            # a keeps the upstream piece, na reaches the mouth
                    for lg in legs:
                        lg["inbound"] = [na["id"] if x == ia else x for x in lg["inbound"]]
                    for cc in conns:
                        cl = m.lane(cc)
                        cl["predecessors"] = [na["id"] if x == ia else x for x in cl["predecessors"]]
                    src, tgt = a, b
                c["id"] = m.next_id("lanes")
                c["predecessors"] = [src["id"]]
                if variant == "merge":
                    tgt["predecessors"] = [x for x in tgt["predecessors"] if x is not None] + [c["id"]]
                else:
                    tgt["predecessors"].append(c["id"])
                    c["successors"] = [tgt["id"]]
                src["successors"].append(c["id"])
                m.lanes.append(c)
                conns.append(c["id"])
                curb_hits += b_hits > 0
                log(f"I{m._cur}: {move} turn {ia} -> {ob} {'merges into' if variant == 'merge' else 'leaves'} "
                    f"lane {ob if variant == 'merge' else ia} {d:.0f} m from the intersection (lane split)")
                done = True
                break
            if done:
                break
        if not done and kink(c0["centerline"]) > 30:
            log(f"I{m._cur}: no {move} connector {ia} -> {ob}: no smooth path fits between the curbs (check the corner curb, draw it by hand if it exists)")
        elif not done:     # keep the tight version, QA will flag it
            c0["id"] = m.next_id("lanes")
            m.lanes.append(c0)
            a["successors"].append(c0["id"])
            b["predecessors"].append(c0["id"])
            conns.append(c0["id"])
            log(f"I{m._cur}: {move} turn {ia} -> {ob} is tight ({kink(c0['centerline']):.0f} deg/m) - check")
    return conns, curb_hits


def extend_legs(m, legs, hd, k):
    """approach lanes end at the stop line, else at the crosswalk's outer edge (straight extension along the leg)."""
    for lg in legs:
        a = lg["axis"]
        nrm = left_of(a)
        ends = []
        for i in lg["inbound"]:
            l = m.lane(i)
            ends += [xy(l["left_boundary"])[-1], xy(l["right_boundary"])[-1]]
        for i in lg["outbound"]:
            l = m.lane(i)
            ends += [xy(l["left_boundary"])[0], xy(l["right_boundary"])[0]]
        ends = np.array(ends)
        s_m = float((ends @ a).min())                 # mouth position along the outward axis
        v_lo, v_hi = float((ends @ nrm).min()), float((ends @ nrm).max())
        targets = []
        for sl in hd["stop_lines"]:
            P = xy(sl["points"])
            if abs(np.dot(unit(P[-1] - P[0]), a)) > 0.5:    # must run across the leg
                continue
            v = P @ nrm
            ov = min(v.max(), v_hi) - max(v.min(), v_lo)
            t = float((P @ a).mean())
            if ov > 0.5 * min(v.max() - v.min(), v_hi - v_lo) and 0.5 < s_m - t < 15.0:
                targets.append(t)
        if not targets:
            for x in hd["crosswalks"]:
                P = np.vstack([xy(x["edge1"]), xy(x["edge2"])])
                v = P @ nrm
                ov = min(v.max(), v_hi) - max(v.min(), v_lo)
                if ov > 0.5 * (v_hi - v_lo):
                    targets.append(float((P @ a).max()))
        targets = [t for t in targets if 0.5 < s_m - t < 15.0]
        if not targets:
            continue
        t = max(targets)                               # the first feature met when driving in
        for i in lg["inbound"] + lg["outbound"]:
            l = m.lane(i)
            inb = i in lg["inbound"]
            for key in ("left_boundary", "right_boundary"):
                B = xy(l[key])
                e = B[-1] if inb else B[0]
                q = e - a * ((e @ a) - t)
                ext = np.linspace(e, q, max(2, int(np.ceil(np.linalg.norm(q - e) / 0.5)) + 1))[1:]
                B = np.vstack([B, ext]) if inb else np.vstack([ext[::-1], B])
                l[key] = P3(B)
            n = max(len(l["left_boundary"]), len(l["right_boundary"]))
            L, R = resample(l["left_boundary"], n=n), resample(l["right_boundary"], n=n)
            l["centerline"] = P3(0.5 * (L + R))
        log(f"I{k}: leg lanes {lg['inbound'] + lg['outbound']} extended {s_m - t:.1f} m to the "
            f"{'stop line' if any(abs(t - x) < 1e-6 for x in targets) and hd['stop_lines'] else 'crosswalk'}")


# ------------------------------------------------------------------ 5. polygon from mouths + curb returns
_ROAD = {}


def road_mask():
    """0.1 m mask of road-level surface seen by the LiDAR (same as s5_build_map.road_level_mask)."""
    if "m" not in _ROAD:
        from s5_build_map import road_level_mask
        mk = road_level_mask(G)
        mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        _ROAD["m"] = cv2.dilate(mk, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    return _ROAD["m"]


def rebuild_polygon(m, legs, conns, curbs, res=0.1):
    """road area of the junction: flood fill from the connectors, walled by curbs (gaps < 8 m closed),
    the approach lanes and the convex hull of the mouths + connectors; connectors always included."""
    if len(legs) < 2 or not conns:
        return None
    cpolys = [lane_poly(m.lane(c)) for c in conns]
    mouth = []
    for lg in legs:
        for i in lg["inbound"]:
            mouth += [xy(m.lane(i)["left_boundary"])[-1], xy(m.lane(i)["right_boundary"])[-1]]
        for i in lg["outbound"]:
            mouth += [xy(m.lane(i)["left_boundary"])[0], xy(m.lane(i)["right_boundary"])[0]]
    pts = np.vstack([np.array(mouth)] + cpolys)
    hull = pts[ConvexHull(pts).vertices]
    o = pts.min(0) - 3.0
    W, H = (np.ceil((pts.max(0) + 3.0 - o) / res).astype(int) + 1)
    px = lambda P: np.round((np.asarray(P) - o) / res).astype(np.int32)
    bound = np.zeros((H, W), np.uint8)
    cv2.fillPoly(bound, [px(hull)], 1)
    bound = cv2.dilate(bound, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    walls = np.zeros((H, W), np.uint8)
    lo_, hi_ = o, pts.max(0) + 3.0
    near = [cb for cb in curbs if ((cb >= lo_ - 10) & (cb <= hi_ + 10)).all(1).any()]
    for cb in near:
        cv2.polylines(walls, [px(cb)], False, 1, thickness=3)
    ends = [p for cb in near for p in (cb[0], cb[-1])]
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            if np.linalg.norm(ends[i] - ends[j]) < 8.0:
                cv2.line(walls, tuple(px(ends[i])), tuple(px(ends[j])), 1, 3)
    for l in m.lanes:
        if not l["is_intersection"]:
            P = lane_poly(l)
            if ((P >= lo_) & (P <= hi_)).all(1).any():
                cv2.fillPoly(walls, [px(P)], 1)
    free = (bound > 0) & (walls == 0)
    rm = road_mask()
    jj, ii = np.meshgrid(np.arange(W), np.arange(H))
    gc = np.round((o[0] + jj * res - G["x0"]) / 0.1 - 0.5).astype(int)
    gr = np.round((o[1] + ii * res - G["y0"]) / 0.1 - 0.5).astype(int)
    inside = (gc >= 0) & (gr >= 0) & (gc < rm.shape[1]) & (gr < rm.shape[0])
    road = np.zeros((H, W), bool)
    road[inside] = rm[gr[inside], gc[inside]] > 0
    if (free & road).sum() > 0.5 * free.sum() * 0.3:
        free &= road
    lab, _ = ndimage.label(free)
    seeds = set()
    for c in conns:
        C = xy(m.lane(c)["centerline"])
        for p in C[int(0.2 * len(C)):int(0.8 * len(C)) + 1]:
            q = px(p)
            if 0 <= q[1] < H and 0 <= q[0] < W and lab[q[1], q[0]]:
                seeds.add(lab[q[1], q[0]])
    region = np.isin(lab, list(seeds)).astype(np.uint8)
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    for P in cpolys:
        cv2.fillPoly(region, [px(P)], 1)
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    region = ndimage.binary_fill_holes(region).astype(np.float32)
    region = (cv2.GaussianBlur(region, (0, 0), 4) > 0.5).astype(np.uint8)      # smooth ragged edges (~0.4 m)
    for P in cpolys:
        cv2.fillPoly(region, [px(P)], 1)
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    c = cv2.approxPolyDP(c, 2.0, True)[:, 0, :].astype(float)
    return c * res + o


# ------------------------------------------------------------------ 6. marks for hand-drawn lanes
def refresh_marks(m):
    lines = [(ln, xy(ln["points"])) for ln in m.hd["lane_lines"] if len(ln["points"]) >= 2]
    for l in m.lanes:
        if l.get("source") != "manual" and l.get("road") != "manual":
            continue
        for side in ("left", "right"):
            B = resample(l[f"{side}_boundary"], 1.0)
            best = None
            for ln, P in lines:
                d = pt_poly(B, P)[0]
                if (d < 0.5).mean() > 0.6 and (best is None or d.mean() < best[0]):
                    best = (d.mean(), ln)
            if best:
                mk = line_mark(best[1])
                if l[f"{side}_mark_type"] != mk:
                    log(f"lane {l['id']}: {side} mark {l[f'{side}_mark_type']} -> {mk} (line {best[1]['id']})")
                    l[f"{side}_mark_type"] = mk


def remove_spikes(m):
    """drop vertices where a polyline folds back on itself (> 150 deg turn), e.g. an accidental vertex drag."""
    for l in m.lanes:
        if l["is_intersection"]:
            continue
        for key in ("left_boundary", "right_boundary", "centerline"):
            P = np.asarray(l[key], float)
            removed = []
            while len(P) > 3:
                v1, v2 = np.diff(P[:, :2], axis=0)[:-1], np.diff(P[:, :2], axis=0)[1:]
                cosang = (v1 * v2).sum(1) / np.maximum(np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1), 1e-9)
                i = int(np.argmin(cosang))
                if cosang[i] > -0.866:
                    break
                removed.append(P[i + 1, :2].round(1).tolist())
                P = np.delete(P, i + 1, axis=0)
            if removed:
                l[key] = P.round(3).tolist()
                l["_fixed"] = True
                log(f"lane {l['id']}: removed fold-back vertex {removed} from {key}")
        if l.pop("_fixed", False):       # rebuild a clean, lightly smoothed centre line from the boundaries
            for key in ("left_boundary", "right_boundary"):
                P = resample(l[key], 1.0)
                for _ in range(3):
                    P[1:-1] = 0.25 * P[:-2] + 0.5 * P[1:-1] + 0.25 * P[2:]
                l[key] = P3(P)
            n = max(len(l["left_boundary"]), len(l["right_boundary"]))
            l["centerline"] = P3(0.5 * (resample(l["left_boundary"], n=n) + resample(l["right_boundary"], n=n)))


SPLIT_NOTE = " (split for a merging/diverging turn)"


def unsplit(m):
    """re-join lanes this script split on an earlier run (so refining twice gives the same map)."""
    for x in [l for l in m.lanes if SPLIT_NOTE in (l.get("note") or "")]:
        ups = [m.lane(p) for p in x["predecessors"]]
        ups = [u for u in ups if u and not u["is_intersection"] and u["successors"] == [x["id"]]]
        if len(ups) != 1:
            continue
        u = ups[0]
        for key in ("left_boundary", "right_boundary", "centerline"):
            u[key] = u[key] + x[key][1:]
        u["successors"] = x["successors"]
        for sid in x["successors"]:
            o = m.lane(sid)
            if o:
                o["predecessors"] = [u["id"] if q == x["id"] else q for q in o["predecessors"]]
        m.lanes.remove(x)
        log(f"lane {x['id']} re-joined to lane {u['id']} (from an earlier refine)")


def mark_edited(hd, auto):
    a = {x["id"]: x for x in auto["lane_lines"]}
    for ln in hd["lane_lines"]:
        if ln.get("source", "auto") == "auto" and ln["id"] in a and ln["points"] != a[ln["id"]]["points"]:
            ln["source"] = "edited"


# ------------------------------------------------------------------ main
def refine(hd, auto, src="map"):
    """refine a map dict in place; returns (hd, log lines). Used by main() and by the review tool's Refine button."""
    LOG.clear()
    edited_xw = {x["id"] for x in hd["crosswalks"]} - {x["id"] for x in auto["crosswalks"]}
    edited_xw |= {x["id"] for x in hd["crosswalks"] for y in auto["crosswalks"]
                  if x["id"] == y["id"] and json.dumps(x["edge1"]) != json.dumps(y["edge1"])}
    m = Map(hd)
    log(f"input {os.path.basename(src)}: {len(m.lanes)} lanes, {len(hd['lane_lines'])} lines, {len(hd['crosswalks'])} crosswalks")

    fix_crosswalks(m)
    mark_edited(hd, auto)
    remove_spikes(m)
    refresh_marks(m)
    centres = intersection_centres(m)

    # drop all connectors (rebuilt below) and their references
    old_conn = {l["id"] for l in m.lanes if l["is_intersection"]}
    m.lanes[:] = [l for l in m.lanes if not l["is_intersection"]]
    for l in m.lanes:
        l["successors"] = [s for s in l["successors"] if s not in old_conn]
        l["predecessors"] = [p for p in l["predecessors"] if p not in old_conn]
    log(f"removed {len(old_conn)} old connector lanes")
    unsplit(m)

    two_way_split(m, centres)
    free = free_boundaries(m, centres)
    arms_from_curbs(m, centres, free)
    for it in hd["intersections"]:
        extend_legs(m, find_legs(m, centres[it["id"]], it["id"], centres), hd, it["id"])
    free = free_boundaries(m, centres)
    arms_from_crosswalks(m, centres, free, edited_xw)

    curbs = m.curbs()
    for it in hd["intersections"]:
        k = it["id"]
        m._cur = k
        C = centres[k]
        legs = find_legs(m, C, k, centres)
        conns, hits = rebuild_connectors(m, it, legs, curbs)
        # centre = mean of the leg mouths (better than the old polygon centroid)
        if legs:
            C = np.mean([np.mean([c["P"] for c in lg["members"]], 0) for lg in legs], 0)
        poly = rebuild_polygon(m, legs, conns, curbs)
        if poly is not None:
            it["polygon"] = P3(poly)
        it["lane_ids"] = conns
        it["legs"] = [dict(name=f"leg {j} ({np.degrees(np.arctan2(lg['axis'][1], lg['axis'][0])):.0f} deg)",
                           inbound=lg["inbound"], outbound=lg["outbound"]) for j, lg in enumerate(legs)]
        ip = Path(xy(it["polygon"]))
        dpoly = lambda P: 0.0 if ip.contains_point(P) else float(pt_poly(P[None], np.vstack([xy(it['polygon']), xy(it['polygon'])[:1]]))[0][0])
        it["crosswalk_ids"] = [x["id"] for x in hd["crosswalks"] if dpoly(np.vstack([xy(x["edge1"]), xy(x["edge2"])]).mean(0)) < 6]
        it["stop_line_ids"] = [s["id"] for s in hd["stop_lines"] if dpoly(xy(s["points"]).mean(0)) < 8]
        it["source"] = "refine"
        log(f"I{k}: {len(legs)} legs {[(len(lg['inbound']), len(lg['outbound'])) for lg in legs]} -> {len(conns)} connectors"
            f" ({hits} with an edge clipping a curb); polygon {'rebuilt (' + str(len(poly)) + ' pts)' if poly is not None else 'kept'}")

    # neighbours must point at existing lanes; ids sorted
    ids = {l["id"] for l in m.lanes}
    for l in m.lanes:
        for nb in ("left_neighbor_id", "right_neighbor_id"):
            if l.get(nb) is not None and l[nb] not in ids:
                l[nb] = None
        l["successors"] = sorted(set(l["successors"]))
        l["predecessors"] = sorted(set(l["predecessors"]))
    m.lanes.sort(key=lambda l: l["id"])
    log(f"result: {len(m.lanes)} lanes ({sum(l['is_intersection'] for l in m.lanes)} connectors)")
    hd.setdefault("meta", {})["refined"] = dict(at=time.strftime("%Y-%m-%dT%H:%M:%S"), source=os.path.basename(src),
                                                by="hdmap_labeling/s9_refine.py", log=list(LOG))
    return hd, list(LOG)


def main():
    """python3 s9_refine.py [in.json] [out.json] [--apply]
    --apply: refine output/hdmap_edit.json in place (the previous version is copied to output/history/)."""
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    apply = "--apply" in sys.argv
    src = args[0] if args else os.path.join(OUT, "hdmap_edit.json")
    dst = args[1] if len(args) > 1 else os.path.join(OUT, "hdmap_refined.json")
    hd = json.load(open(src))
    auto = json.load(open(os.path.join(OUT, "hdmap_auto.json")))
    refine(hd, auto, src)
    json.dump(hd, open(dst, "w"))
    print("wrote", dst)
    if apply:
        import shutil
        edit = os.path.join(OUT, "hdmap_edit.json")
        os.makedirs(os.path.join(OUT, "history"), exist_ok=True)
        if os.path.exists(edit):
            bk = os.path.join(OUT, "history", time.strftime("hdmap_before_refine_%Y%m%d_%H%M%S.json"))
            shutil.copy(edit, bk)
            print("previous", edit, "->", bk)
        shutil.copy(dst, edit)
        print("applied ->", edit)


if __name__ == "__main__":
    main()
