"""Render the Frenet strip with current detections (for QA)."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402

DS, DD = 0.1, 0.05


def render(out_prefix, s_per_row=200.0, extra=None):
    P = np.nan_to_num(np.load(os.path.join(OUT, "strip_paint.npy")).astype(np.float32))
    H = np.load(os.path.join(OUT, "strip_height_grad.npy")) if os.path.exists(os.path.join(OUT, "strip_height_grad.npy")) else None
    nd = P.shape[1]
    d_max = (nd - 1) * DD / 2
    img = (np.clip(P, 0, 1) * 200).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if H is not None:
        hg = np.clip(np.nan_to_num(H.astype(np.float32)) * 300, 0, 120).astype(np.uint8)
        img[..., 0] = np.maximum(img[..., 0], hg)
    # s along x, scale 0.2 m/px; d along y, top = +d
    img = img[::2, ::2].transpose(1, 0, 2)[::-1].copy()
    sc_s, sc_d = 0.2, 0.1

    def px(s, d):
        return int(s / sc_s), int((d_max - d) / sc_d)

    tr = json.load(open(os.path.join(OUT, "tracks_lines.json")))["tracks"]
    for t in tr:
        for r in t["runs"]:
            ss = np.array(t["s"]); dd = np.array(t["d"])
            m = (ss >= r["s0"] - 0.5) & (ss <= r["s1"] + 0.5)
            yellow = (r["yellow"] or 0) > 0.06
            col = (0, 220, 255) if yellow else (255, 255, 255)
            if r["pattern"] == "dashed":
                col = (0, 160, 255) if yellow else (200, 120, 255)
            pts = np.array([px(a, b) for a, b in zip(ss[m], dd[m])], np.int32)
            cv2.polylines(img, [pts], False, col, 2 if r["double"] else 1)
        cv2.putText(img, str(t["id"]), px(t["s"][0], t["d"][0] + 0.3), 0, 0.35, (0, 255, 0), 1)
    cf = os.path.join(OUT, "tracks_curbs.json")
    if os.path.exists(cf):
        for t in json.load(open(cf))["tracks"]:
            pts = np.array([px(a, b) for a, b in zip(t["s"], t["d"])], np.int32)
            cv2.polylines(img, [pts], False, (60, 60, 255), 1)
    if extra:
        extra(img, px)
    W = int(s_per_row / sc_s)
    rows = []
    for k in range(0, img.shape[1], W):
        blk = np.zeros((img.shape[0], W, 3), np.uint8)
        part = img[:, k:k + W]
        blk[:, :part.shape[1]] = part
        for x in range(0, W, 50):
            cv2.putText(blk, str(int((k + x) * sc_s)), (x, 12), 0, 0.35, (0, 255, 255), 1)
        rows.append(blk)
    for i in range(0, len(rows), 2):
        cv2.imwrite(f"{out_prefix}_{i // 2}.png", np.vstack(rows[i:i + 2]))


if __name__ == "__main__":
    render(sys.argv[1])
