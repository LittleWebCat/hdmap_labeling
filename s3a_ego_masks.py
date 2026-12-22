"""Ego-vehicle body masks per camera (True = car body: hood, trunk, hitch).

Each camera's mask comes from rig.json: "ego_mask" is a list of pixel polygons [[x, y], ...] traced on
full-resolution frames, and/or "ego_mask_image" is a PNG the size of the image (non-zero = car body).
A glossy hood reflects the scene, so a mask learned from image change does not work; trace it once.
Writes output/ego_masks.npz and output/ego_mask_<camera>.jpg (the mask drawn on one frame, for checking).
"""
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT, REC, cam_cfg, calib, camera_index, cams, rec_path  # noqa: E402


def main():
    os.makedirs(OUT, exist_ok=True)
    out = {}
    for cam in cams():
        c = calib()[cam]
        cfg = cam_cfg(cam)
        m = np.zeros((c["H"], c["W"]), np.uint8)
        for poly in cfg.get("ego_mask", []):
            cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
        if cfg.get("ego_mask_image"):
            im = cv2.imread(rec_path(cfg["ego_mask_image"]), cv2.IMREAD_GRAYSCALE)
            if im is None or im.shape != m.shape:
                sys.exit(f"{cam}: ego_mask_image must be a {c['W']}x{c['H']} image")
            m |= (im > 0).astype(np.uint8)
        out[cam] = m > 0
        files = camera_index()[cam][2]
        if files:
            vis = cv2.imread(os.path.join(REC, files[min(2000, len(files) // 2)]))
            if vis is not None and vis.shape[:2] == m.shape:
                vis[out[cam]] = (0.5 * vis[out[cam]] + [0, 0, 127]).astype(np.uint8)
                cv2.imwrite(os.path.join(OUT, f"ego_mask_{cam}.jpg"),
                            cv2.resize(vis, (vis.shape[1] // 3, vis.shape[0] // 3)))
            elif vis is not None:
                print(f"warning: {cam} images are {vis.shape[1]}x{vis.shape[0]}, calibration says {c['W']}x{c['H']}")
        print(cam, "body fraction", round(out[cam].mean(), 3))
    np.savez_compressed(os.path.join(OUT, "ego_masks.npz"), **out)


if __name__ == "__main__":
    main()
