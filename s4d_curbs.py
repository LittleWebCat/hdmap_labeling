"""Step 4d: road edges (curbs) left/right of the driven route from the LiDAR
height-step strip. Short gaps (driveways, curb ramps <= 14 m) are bridged and
flagged; longer gaps are openings (cross streets / intersections)."""
import json
import os
import sys
import warnings

import numpy as np
from scipy import ndimage
from scipy.interpolate import UnivariateSpline

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402
from frenet import RefLine  # noqa: E402
import s2_ground_map as s2  # noqa: E402

warnings.filterwarnings("ignore")
DS, DD = 0.1, 0.05
STEP_MIN = 0.045       # m height rise over 0.3 m
D_MIN = 1.2            # ignore steps closer than this to the ego path
BRIDGE_MAX = 14.0      # m


def first_step(row_side, dabs, thr):
    idx = np.flatnonzero((row_side > thr) & (dabs > D_MIN))
    if not len(idx):
        return np.nan
    i = idx[0]
    # refine to the local maximum of the step response
    j = i
    while j + 1 < len(row_side) and row_side[j + 1] >= row_side[j]:
        j += 1
    return j


def runs_from(valid):
    out, start = [], None
    for i, v in enumerate(np.r_[valid, False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    return out


def height_strips(ref, g, d_max=18.0):
    """height strip + outward height-step response for any reference line."""
    from frenet import sample_strip
    h = np.load(os.path.join(OUT, "bev", "height.npy"), mmap_mode="r")
    hs, dv = sample_strip(np.asarray(h), g, 0.1, ref, d_max=d_max)
    fill = np.nanmedian(hs) if np.isfinite(hs).any() else 0.0
    hsm = ndimage.uniform_filter1d(np.nan_to_num(hs, nan=fill), 10, axis=0)
    k = 3
    gr = np.roll(hsm, -k, axis=1) - np.roll(hsm, k, axis=1)
    valid = np.isfinite(hs) & np.isfinite(np.roll(hs, -k, 1)) & np.isfinite(np.roll(hs, k, 1))
    side = np.where(dv[None, :] > 0, gr, -gr)
    side[~valid] = 0
    return hs.astype(np.float32), np.clip(side, 0, None).astype(np.float32)


def main():
    ref = RefLine(s2.load_poses())
    G = np.load(os.path.join(OUT, "strip_height_grad.npy")).astype(np.float32)
    H = np.load(os.path.join(OUT, "strip_height.npy")).astype(np.float32)
    tracks = extract_curbs(G, H, ref)
    json.dump(dict(tracks=tracks), open(os.path.join(OUT, "tracks_curbs.json"), "w"))
    print("curb tracks", len(tracks))
    for t in tracks:
        print(t["id"], t["side"], f"s {t['s'][0]:.0f}-{t['s'][-1]:.0f} d {np.median(t['d']):+.2f}", "bridged", [[round(a), round(b)] for a, b in t["bridged"]])


def extract_curbs(G, H, ref, min_len=4.0):
    S, ND = G.shape
    dvals = np.arange(ND) * DD - (ND - 1) * DD / 2
    tracks = []
    for side in (+1, -1):
        cols = np.flatnonzero(dvals * side > 0)
        if side < 0:
            cols = cols[::-1]          # outward order
        dabs = np.abs(dvals[cols])
        raw = np.full(S, np.nan)
        for r in range(0, S, 2):
            j = first_step(G[r, cols], dabs, STEP_MIN)
            if np.isfinite(j):
                # require elevated surface outside (curb top / sidewalk), not a lone bump
                c = cols[int(j)]
                out = cols[min(int(j) + 8, len(cols) - 1)]
                inn = cols[max(int(j) - 8, 0)]
                if np.isfinite(H[r, out]) and np.isfinite(H[r, inn]) and H[r, out] - H[r, inn] > 0.05:
                    raw[r] = dvals[c]
        # fill odd rows, robust along-s filtering
        good = np.isfinite(raw)
        idx = np.arange(S)
        med = ndimage.generic_filter(np.where(good, raw, np.nan), np.nanmedian, size=41, mode="nearest") \
            if False else None
        # fast robust median: work on decimated series
        dec = raw[::10]
        decm = np.array([np.nanmedian(dec[max(0, i - 4):i + 5]) if np.isfinite(dec[max(0, i - 4):i + 5]).sum() >= 3 else np.nan
                         for i in range(len(dec))])
        medf = np.interp(idx, idx[::10][np.isfinite(decm)], decm[np.isfinite(decm)]) if np.isfinite(decm).any() else raw
        ok = good & (np.abs(raw - medf) < 0.35)
        # contiguous runs (allow 1.5 m holes)
        okd = ndimage.binary_closing(ok, structure=np.ones(15))
        okd = ndimage.binary_opening(okd, structure=np.ones(30))   # >= 3 m
        runs = runs_from(okd)
        # split runs at lateral jumps > 0.6 m
        pieces = []
        for a, b in runs:
            sel = np.arange(a, b)
            sel = sel[ok[sel]]
            if len(sel) < 20:
                continue
            jumps = np.flatnonzero(np.abs(np.diff(raw[sel])) > 0.6)
            cuts = np.r_[0, jumps + 1, len(sel)]
            for u, v in zip(cuts[:-1], cuts[1:]):
                if (sel[v - 1] - sel[u]) * DS >= 3.0:
                    pieces.append(sel[u:v])
        smooth = []
        for p in pieces:
            ss, dd = p * DS, raw[p]
            sp = UnivariateSpline(ss, dd, k=3, s=len(ss) * 0.05 ** 2)
            grid_s = np.arange(ss[0], ss[-1] + 1e-6, 0.5)
            smooth.append(dict(s=grid_s, d=sp(grid_s)))
        # bridge short gaps between consecutive pieces with similar offset
        merged = []
        for p in smooth:
            if merged:
                q = merged[-1]
                gap = p["s"][0] - q["s"][-1]
                if 0 < gap <= BRIDGE_MAX and abs(p["d"][0] - q["d"][-1]) < 1.0:
                    bs = np.arange(q["s"][-1] + 0.5, p["s"][0], 0.5)
                    # cubic Hermite-ish blend using end slopes
                    t = (bs - q["s"][-1]) / gap
                    slope_q = (q["d"][-1] - q["d"][max(-5, -len(q["d"]))]) / max(q["s"][-1] - q["s"][max(-5, -len(q["s"]))], 1e-3)
                    slope_p = (p["d"][min(4, len(p["d"]) - 1)] - p["d"][0]) / max(p["s"][min(4, len(p["s"]) - 1)] - p["s"][0], 1e-3)
                    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
                    bd = h00 * q["d"][-1] + h10 * gap * slope_q + h01 * p["d"][0] + h11 * gap * slope_p
                    q["bridged"] = q.get("bridged", []) + [[float(q["s"][-1]), float(p["s"][0])]]
                    q["s"] = np.r_[q["s"], bs, p["s"]]
                    q["d"] = np.r_[q["d"], bd, p["d"]]
                    q["bridged"] += p.get("bridged", [])
                    continue
            merged.append(p)
        for m in merged:
            if m["s"][-1] - m["s"][0] < min_len:
                continue
            tracks.append(dict(side="left" if side > 0 else "right", s=np.round(m["s"], 2).tolist(),
                               d=np.round(m["d"], 3).tolist(), bridged=m.get("bridged", [])))
    for n, t in enumerate(tracks):
        t["id"] = n
        t["xy"] = ref.to_world(np.array(t["s"]), np.array(t["d"])).round(3).tolist()
    return tracks


if __name__ == "__main__":
    main()
