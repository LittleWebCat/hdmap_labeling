"""Step 4a: paint (road marking) evidence raster at 0.05 m.

lidar_contrast = reflectivity / local road background (2 m median)
cam_white / cam_yellow = colour evidence from the orthophoto
paint = fused probability-like score in [0, 1]
"""
import json
import os
import sys
import warnings

import cv2
import numpy as np
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT  # noqa: E402

BEV = os.path.join(OUT, "bev")
warnings.filterwarnings("ignore")


def block_reduce_nanmedian(a, b):
    H, W = a.shape
    H2, W2 = H // b, W // b
    v = a[:H2 * b, :W2 * b].reshape(H2, b, W2, b).transpose(0, 2, 1, 3).reshape(H2, W2, b * b)
    return np.nanmedian(v, axis=2)


def fill_nearest(a):
    m = np.isfinite(a)
    if m.all():
        return a
    idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
    return a[tuple(idx)]


def local_background(a, block=8, size=5):
    coarse = block_reduce_nanmedian(a, block)
    valid = np.isfinite(coarse)
    coarse = fill_nearest(coarse) if valid.any() else coarse
    coarse = ndimage.median_filter(coarse, size=size)
    up = cv2.resize(coarse.astype(np.float32), (coarse.shape[1] * block, coarse.shape[0] * block),
                    interpolation=cv2.INTER_LINEAR)
    out = np.full(a.shape, np.nan, np.float32)
    out[:up.shape[0], :up.shape[1]] = up
    return fill_nearest(out)


def main():
    g = json.load(open(os.path.join(BEV, "grid.json")))
    refl = np.load(os.path.join(BEV, "refl.npy"))
    bg = local_background(refl)
    contrast = refl / np.maximum(bg, 3.0)
    contrast[~np.isfinite(refl)] = np.nan
    np.save(os.path.join(BEV, "lidar_contrast.npy"), contrast.astype(np.float16))
    p_lidar = np.clip((np.nan_to_num(contrast, nan=0) - 1.6) / (3.0 - 1.6), 0, 1)

    rgb_f = os.path.join(BEV, "rgb.png")
    if os.path.exists(rgb_f):
        bgr = cv2.imread(rgb_f).astype(np.float32)
        b, gch, r = bgr[..., 0], bgr[..., 1], bgr[..., 2]
        has = bgr.sum(-1) > 0
        lum = 0.299 * r + 0.587 * gch + 0.114 * b
        lum[~has] = np.nan
        lbg = local_background(lum)
        white = (lum - lbg) / np.maximum(lbg, 20)          # relative brightness
        yellow = ((r + gch) / 2 - b) / np.maximum(lum, 20)  # yellowness (chroma toward yellow)
        yellow_bg = local_background(np.where(has, yellow, np.nan))
        ychroma = yellow - yellow_bg
        white[~has] = np.nan
        ychroma[~has] = np.nan
        np.save(os.path.join(BEV, "cam_bright.npy"), white.astype(np.float16))
        np.save(os.path.join(BEV, "cam_yellow.npy"), ychroma.astype(np.float16))
        p_cam = np.clip((np.nan_to_num(white, nan=0) - 0.15) / 0.35, 0, 1)
        p_cam = np.maximum(p_cam, np.clip((np.nan_to_num(ychroma, nan=0) - 0.08) / 0.15, 0, 1))
        ll_f = os.path.join(BEV, "ll_prob.npy")
        p_ll = np.nan_to_num(np.load(ll_f).astype(np.float32), nan=0) if os.path.exists(ll_f) else 0
        # LiDAR is geometrically sharpest -> main term; camera + model confirm/fill
        paint = np.clip(0.6 * p_lidar + 0.25 * p_cam + 0.15 * p_ll, 0, 1)
        paint = np.maximum(paint, np.minimum(p_lidar, 1.0) * 0.9)
    else:  # no cameras: LiDAR only, and no colour evidence (every line is classified white)
        paint = p_lidar
        none = np.full(refl.shape, np.nan, np.float16)
        np.save(os.path.join(BEV, "cam_bright.npy"), none)
        np.save(os.path.join(BEV, "cam_yellow.npy"), none)
    paint[~np.isfinite(refl)] = 0
    np.save(os.path.join(BEV, "paint.npy"), paint.astype(np.float16))
    print("paint>0.5 fraction", float((paint > 0.5).mean()))


if __name__ == "__main__":
    main()
