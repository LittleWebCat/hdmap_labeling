"""Render hdmap JSON over the BEV (paint or rgb) for QA."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402

BEV = os.path.join(OUT, "bev")
COL = {
    "SOLID_WHITE": (255, 255, 255), "DASHED_WHITE": (200, 200, 200), "DOUBLE_SOLID_YELLOW": (0, 210, 255),
    "SOLID_YELLOW": (0, 230, 255), "DASHED_YELLOW": (0, 180, 255), "DOUBLE_DASH_YELLOW": (0, 160, 230),
    "DOUBLE_SOLID_WHITE": (255, 255, 255), "NONE": (120, 120, 120), "CURB": (60, 60, 255), "PARKING_EDGE": (255, 120, 255),
}


def render(hd, cx, cy, half, scale=0.05, base="paint", path=None, lanes=True):
    g = json.load(open(os.path.join(BEV, "grid.json")))
    c0 = int((cx - half - g["x0"]) / 0.05)
    r0 = int((cy - half - g["y0"]) / 0.05)
    n = int(2 * half / 0.05)
    if base == "rgb":
        im = cv2.imread(os.path.join(BEV, "rgb.png"))[r0:r0 + n, c0:c0 + n][::-1]
        im = (im * 0.75).astype(np.uint8)
    else:
        p = np.load(os.path.join(BEV, "paint.npy"), mmap_mode="r")[r0:r0 + n, c0:c0 + n][::-1].astype(np.float32)
        im = cv2.cvtColor((np.clip(p, 0, 1) * 150).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    f = 0.05 / scale
    if f != 1:
        im = cv2.resize(im, (int(n * f), int(n * f)), interpolation=cv2.INTER_AREA)
    H = im.shape[0]

    def px(pts):
        pts = np.asarray(pts)[:, :2]
        return np.stack([(pts[:, 0] - (cx - half)) / scale, H - 1 - (pts[:, 1] - (cy - half)) / scale], 1).astype(np.int32)

    ov = im.copy()
    for it in hd.get("intersections", []):
        cv2.fillPoly(ov, [px(it["polygon"])], (90, 40, 0))
    if lanes:
        for l in hd["lanes"]:
            poly = np.vstack([np.array(l["left_boundary"])[:, :2], np.array(l["right_boundary"])[::-1, :2]])
            col = (0, 90, 0) if l["direction"] == "with_route" else (0, 60, 110)
            if l["is_intersection"]:
                col = (80, 0, 80)
            if l["lane_type"] == "PARKING":
                col = (90, 90, 0)
            cv2.fillPoly(ov, [px(poly)], col)
    im = cv2.addWeighted(ov, 0.45, im, 0.55, 0)
    for x in hd.get("crosswalks", []):
        poly = [x["edge1"][0], x["edge1"][1], x["edge2"][1], x["edge2"][0]]
        cv2.polylines(im, [px(poly)], True, (255, 0, 255), 2)
    for x in hd.get("stop_lines", []):
        cv2.polylines(im, [px(x["points"])], False, (0, 0, 255), 3)
    for ln in hd["lane_lines"]:
        col = COL.get(ln["mark_type"], (0, 255, 0))
        cv2.polylines(im, [px(ln["points"])], False, col, 1 if ln["virtual"] else 2)
    if lanes:
        for l in hd["lanes"]:
            c = px(l["centerline"])
            cv2.polylines(im, [c], False, (0, 255, 0) if not l["is_intersection"] else (255, 0, 255), 1)
            if len(c) > 4:
                m = len(c) // 2
                a, b = c[m - 2], c[m + 2]
                cv2.arrowedLine(im, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, 255, 0), 1, tipLength=2)
            cv2.putText(im, str(l["id"]), tuple(int(v) for v in c[len(c) // 2]), 0, 0.35, (180, 255, 180), 1)
    if path:
        cv2.imwrite(path, im)
    return im


if __name__ == "__main__":
    hd = json.load(open(sys.argv[1]))
    cx, cy, half = map(float, sys.argv[2:5])
    render(hd, cx, cy, half, scale=float(sys.argv[6]) if len(sys.argv) > 6 else 0.05, path=sys.argv[5])
