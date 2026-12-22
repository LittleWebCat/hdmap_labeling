"""Ego-vehicle body masks per camera (True = car body: hood, trunk, hitch).
The glossy hood reflects the scene, so a temporal-variance mask fails; polygons
were traced on full-resolution frames (see output/ego_mask_*.jpg for checks)."""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import CAMS, OUT, REC, calib, camera_index  # noqa: E402

POLYS = {
    "front_mid": [[(0, 960), (300, 900), (500, 840), (590, 770), (700, 735), (1220, 730), (1360, 770),
                   (1500, 840), (1700, 890), (1920, 930), (1920, 1080), (0, 1080)]],
    "back": [[(0, 980), (700, 965), (1300, 965), (1920, 980), (1920, 1080), (0, 1080)],
             [(0, 820), (90, 840), (210, 885), (320, 950), (400, 1000), (500, 1080), (0, 1080)]],
}


def main():
    out = {}
    for cam in CAMS:
        c = calib()[cam]
        m = np.zeros((c["H"], c["W"]), np.uint8)
        for poly in POLYS.get(cam, []):
            cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
        out[cam] = m > 0
        files = camera_index()[cam][2]
        vis = cv2.imread(os.path.join(REC, files[2000]))
        vis[out[cam]] = (0.5 * vis[out[cam]] + [0, 0, 127]).astype(np.uint8)
        cv2.imwrite(os.path.join(OUT, f"ego_mask_{cam}.jpg"), cv2.resize(vis, (vis.shape[1] // 3, vis.shape[0] // 3)))
        print(cam, "body fraction", round(out[cam].mean(), 3))
    np.savez_compressed(os.path.join(OUT, "ego_masks.npz"), **out)


if __name__ == "__main__":
    main()
