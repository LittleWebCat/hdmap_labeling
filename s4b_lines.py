"""Step 4b: continuous longitudinal line tracks in the Frenet strip.

Paint strip P(s, d) (0.1 m x 0.05 m) -> narrow-line response R -> 12 m coverage
-> peak tracking -> sub-cell refinement -> smoothing spline -> per-run type
(solid/dashed, white/yellow, single/double).
Writes output/tracks_lines.json (Frenet + world polylines).
"""
import json
import os
import sys
import warnings

import numpy as np
from scipy import ndimage, signal
from scipy.interpolate import UnivariateSpline

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402
from frenet import RefLine, grid, sample_strip  # noqa: E402
import s2_ground_map as s2  # noqa: E402

warnings.filterwarnings("ignore")
BEV = os.path.join(OUT, "bev")
DS, DD = 0.1, 0.05


def line_response(P):
    """Narrow (<= 0.3 m) longitudinal line response in [0, 1]."""
    Pl = ndimage.uniform_filter1d(P, 3, axis=1)                  # 0.15 m lateral
    k = int(round(0.35 / DD))
    left = np.roll(Pl, k, axis=1)
    right = np.roll(Pl, -k, axis=1)
    R = Pl - np.minimum(left, right) * 0.8
    R = np.clip(R, 0, 1)
    # longitudinal support: needs >= ~0.6 m of paint along s (kills stop lines, hatch, arrows' heads)
    R = ndimage.minimum_filter1d(ndimage.uniform_filter1d(R, 5, axis=0), 5, axis=0)
    return R


def coverage(R, win_m=12.0, thr=0.35):
    on = (ndimage.maximum_filter1d(R, 3, axis=1) > thr).astype(np.float32)
    return ndimage.uniform_filter1d(on, int(win_m / DS), axis=0)


def track_peaks(C, dvals, step=5, cmin=0.14, max_jump=0.18, max_gap=30, min_len_m=8.0):
    """Greedy multi-target tracking of lateral peaks every `step` rows."""
    tracks, active = [], []
    for i in range(0, C.shape[0], step):
        row = C[i]
        pk, prop = signal.find_peaks(row, height=cmin, distance=4, prominence=0.06)
        used = set()
        for t in active:
            if not len(pk):
                continue
            dd = np.abs(dvals[pk] - t["d"][-1])
            j = int(np.argmin(dd))
            if dd[j] <= max_jump * (1 + (i - t["i"][-1]) / step * 0.3) and j not in used:
                used.add(j)
                t["i"].append(i)
                t["d"].append(float(dvals[pk[j]]))
                t["c"].append(float(row[pk[j]]))
        for j in range(len(pk)):
            if j not in used:
                active.append(dict(i=[i], d=[float(dvals[pk[j]])], c=[float(row[pk[j]])]))
        still = []
        for t in active:
            if i - t["i"][-1] > max_gap:
                tracks.append(t)
            else:
                still.append(t)
        active = still
    tracks += active
    return [t for t in tracks if (t["i"][-1] - t["i"][0]) * DS >= min_len_m]


def refine(t, R, dvals, half=0.22):
    """per-row centroid of R near the coarse track -> smoothing spline d(s)."""
    i0, i1 = t["i"][0], t["i"][-1]
    rows = np.arange(i0, i1 + 1)
    dcoarse = np.interp(rows, t["i"], t["d"])
    obs_s, obs_d, obs_w = [], [], []
    for r, dc in zip(rows, dcoarse):
        lo = np.searchsorted(dvals, dc - half)
        hi = np.searchsorted(dvals, dc + half)
        seg = R[r, lo:hi]
        if seg.size and seg.max() > 0.35:
            w = np.clip(seg - 0.2, 0, None)
            obs_s.append(r * DS)
            obs_d.append(float(np.sum(w * dvals[lo:hi]) / np.sum(w)))
            obs_w.append(float(seg.max()))
    if len(obs_s) < 15:
        return None
    # painted length must be real (>= 5 m of paint, or >= 2 separate dashes)
    gaps = np.diff(obs_s) > 0.6
    n_pieces = int(gaps.sum()) + 1
    if len(obs_s) * DS < 4.0 and n_pieces < 2:
        return None
    obs_s, obs_d, obs_w = map(np.array, (obs_s, obs_d, obs_w))
    # painted extent = first/last observation (dashes may extend the coarse track)
    s0, s1 = obs_s[0], obs_s[-1]
    # robust smoothing: two passes, drop outliers
    keep = np.ones(len(obs_s), bool)
    for _ in range(2):
        sp = UnivariateSpline(obs_s[keep], obs_d[keep], w=obs_w[keep], k=3,
                              s=keep.sum() * 0.03 ** 2)
        res = np.abs(obs_d - sp(obs_s))
        keep = res < max(0.12, 3 * np.median(res[keep]))
    ss = np.arange(s0, s1 + 1e-6, 0.5)
    if ss[-1] < s1:
        ss = np.r_[ss, s1]
    return dict(s=ss, d=sp(ss), obs_s=obs_s[keep], obs_d=obs_d[keep])


def classify_runs(tr, R, Y, dvals, P):
    """split a refined track into runs with constant (pattern, colour, double)."""
    ss = np.arange(tr["s"][0], tr["s"][-1], DS)
    dd = np.interp(ss, tr["s"], tr["d"])
    rows = np.clip((ss / DS).round().astype(int), 0, R.shape[0] - 1)
    cols = np.clip(np.searchsorted(dvals, dd), 3, len(dvals) - 4)
    on = np.array([R[r, c - 3:c + 4].max() > 0.35 for r, c in zip(rows, cols)], float)
    yel = np.array([np.nanmean(Y[r, c - 3:c + 4]) for r, c in zip(rows, cols)])
    # lateral paint profile -> width / double detection
    prof = np.array([P[r, c - 8:c + 9] for r, c in zip(rows, cols)])
    cov = ndimage.uniform_filter1d(on, int(12 / DS), mode="nearest")
    pattern = np.where(cov > 0.72, 1, np.where(cov > 0.12, 2, 0))  # 1 solid, 2 dashed, 0 none
    # smooth labels: majority over 6 m
    lab = pattern.copy()
    k = int(6 / DS)
    for v in (1, 2, 0):
        pass
    votes = np.stack([ndimage.uniform_filter1d((pattern == v).astype(float), k, mode="nearest") for v in (0, 1, 2)])
    lab = np.array([0, 1, 2])[np.argmax(votes, 0)]
    runs = []
    start = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[start]:
            runs.append([start, i, int(lab[start])])
            start = i
    # merge runs shorter than 5 m into the previous one
    merged = []
    for r in runs:
        if merged and (r[1] - r[0]) * DS < 5.0:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    if len(merged) > 1 and (merged[0][1] - merged[0][0]) * DS < 5.0:
        merged[1][0] = merged[0][0]
        merged = merged[1:]
    out = []
    for a, b, v in merged:
        sel = slice(a, b)
        painted = on[sel] > 0
        y = np.nanmedian(yel[sel][painted]) if painted.any() else np.nan
        pr = prof[sel][painted].mean(0) if painted.any() else np.zeros(17)
        pk, _ = signal.find_peaks(pr, height=pr.max() * 0.55 if pr.max() > 0 else 1, distance=3)
        width = float((pr > pr.max() * 0.5).sum() * DD) if pr.max() > 0 else 0.0
        two_peaks = False
        if len(pk) >= 2:
            a, b = int(pk.min()), int(pk.max())
            dip = pr[a:b + 1].min() / max(min(pr[a], pr[b]), 1e-6)
            two_peaks = (b - a) * DD >= 0.15 and dip < 0.75
        is_yellow = np.isfinite(y) and y > 0.06
        # double lines: a real two-peak profile; for yellow centre lines also a wide merged profile
        double = bool(two_peaks or (is_yellow and width >= 0.30))
        out.append(dict(s0=float(ss[a]), s1=float(ss[min(b, len(ss) - 1)]), pattern=["none", "solid", "dashed"][v],
                        yellow=float(y) if np.isfinite(y) else None, painted_frac=float(on[sel].mean()),
                        width_m=round(width, 2), double=double))
    return out


def main():
    poses = s2.load_poses()
    ref = RefLine(poses)
    g = grid()
    P = np.nan_to_num(np.load(os.path.join(OUT, "strip_paint.npy")).astype(np.float32))
    cy = np.load(os.path.join(BEV, "cam_yellow.npy")).astype(np.float32)
    Y, dvals = sample_strip(cy, g, 0.05, ref)
    np.save(os.path.join(OUT, "strip_yellow.npy"), Y.astype(np.float16))
    # mask crosswalk / stop-line areas if already detected
    xw = os.path.join(OUT, "crosswalks_stoplines_mask.npy")
    if os.path.exists(xw):
        M, _ = sample_strip(np.load(xw).astype(np.float32), g, 0.05, ref, order=0, cval=0)
        P = P * (M < 0.5)
    R = line_response(P)
    C = coverage(R)
    np.save(os.path.join(OUT, "strip_R.npy"), R.astype(np.float16))
    raw = track_peaks(C, dvals)
    print("coarse tracks", len(raw))
    tracks = []
    for t in raw:
        tr = refine(t, R, dvals)
        if tr is None:
            continue
        runs = classify_runs(tr, R, Y, dvals, P)
        runs = [r for r in runs if r["pattern"] != "none"]
        if not runs:
            continue
        tracks.append(dict(s=tr["s"].tolist(), d=tr["d"].tolist(), runs=runs))
    # de-duplicate tracks that run on top of each other (keep the longer)
    tracks.sort(key=lambda t: -(t["s"][-1] - t["s"][0]))
    kept = []
    for t in tracks:
        dup = False
        for k in kept:
            s0, s1 = max(t["s"][0], k["s"][0]), min(t["s"][-1], k["s"][-1])
            if s1 - s0 > 0.5 * (t["s"][-1] - t["s"][0]):
                ss = np.linspace(s0, s1, 20)
                if np.median(np.abs(np.interp(ss, t["s"], t["d"]) - np.interp(ss, k["s"], k["d"]))) < 0.2:
                    dup = True
                    break
        if not dup:
            kept.append(t)
    kept.sort(key=lambda t: (t["s"][0], t["d"][0]))
    for n, t in enumerate(kept):
        t["id"] = n
        t["xy"] = ref.to_world(np.array(t["s"]), np.array(t["d"])).round(3).tolist()
    json.dump(dict(tracks=kept), open(os.path.join(OUT, "tracks_lines.json"), "w"))
    print("line tracks", len(kept))
    for t in kept:
        print(t["id"], f"s {t['s'][0]:.0f}-{t['s'][-1]:.0f} d {np.mean(t['d']):+.2f}",
              [(round(r['s0']), round(r['s1']), r['pattern'], None if r['yellow'] is None else round(r['yellow'], 2), r['double'], r['width_m']) for r in t["runs"]])


if __name__ == "__main__":
    main()
