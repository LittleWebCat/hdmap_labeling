#!/usr/bin/env python3
"""Blur people and vehicles in a recording's camera images, in place, before sharing them.

  python3 tools/blur_people_vehicles.py <recording> --model yolo11x-seg.pt [--conf 0.1] [--sheet check.jpg]

Every person and vehicle (car, motorcycle, bus, truck, bicycle) that a COCO YOLO model finds is blurred
over its whole outline (segmentation model) or box (detection model), slightly enlarged. That hides faces
and licence plates without a face or plate detector, at the cost of blurring whole cars and people; the
road, its paint and the map labels stay sharp. Automatic detection can miss small or hidden objects, so
look at the images (or the --sheet contact sheet) before publishing. Needs `pip install ultralytics`.
Images listed in <recording>/cameras.csv are rewritten; keep a copy if you need the originals.
"""
import argparse
import csv
import os

import cv2
import numpy as np

CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def blur_region(img, mask):
    """Strong blur inside mask (uint8 0/1), feathered at the edge."""
    if not mask.any():
        return img
    k = max(31, (min(img.shape[:2]) // 12) | 1)
    soft = cv2.GaussianBlur(mask.astype(np.float32), (21, 21), 0)[..., None]
    soft = np.clip(soft * 2, 0, 1)
    blurred = cv2.GaussianBlur(cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), (k // 4 | 1,) * 2, 0)
    blurred = cv2.resize(blurred, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return (img * (1 - soft) + blurred * soft).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("recording")
    ap.add_argument("--model", required=True, help="COCO YOLO weights, e.g. yolo11x-seg.pt")
    ap.add_argument("--conf", type=float, default=0.10, help="detection threshold (low = blur more)")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--grow", type=float, default=0.12, help="enlarge each region by this fraction of its size")
    ap.add_argument("--sheet", help="write a contact sheet of the frames with the most people here")
    a = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(a.model)
    rows = list(csv.DictReader(open(os.path.join(a.recording, "cameras.csv"))))
    stats, per_class, worst = [], {c: 0 for c in CLASSES.values()}, []
    for n, r in enumerate(rows):
        f = os.path.join(a.recording, r["file"])
        img = cv2.imread(f)
        if img is None:
            continue
        H, W = img.shape[:2]
        res = model.predict(img, imgsz=a.imgsz, conf=a.conf, classes=list(CLASSES), verbose=False, retina_masks=True)[0]
        mask = np.zeros((H, W), np.uint8)
        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None else np.zeros((0, 4))
        cls = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else []
        conf = res.boxes.conf.cpu().numpy() if res.boxes is not None else []
        segs = res.masks.data.cpu().numpy() if res.masks is not None else None
        n_obj, n_person = 0, 0
        for i, (b, c) in enumerate(zip(boxes, cls)):
            x0, y0, x1, y1 = b
            if CLASSES[c] != "person" and x1 - x0 > 0.4 * W and y1 > 0.65 * H and conf[i] < 0.5:
                continue  # our own car's hood or trunk (wide, low, weak): keep the road in front sharp
            per_class[CLASSES[c]] += 1
            n_obj += 1
            n_person += CLASSES[c] == "person"
            gx, gy = (x1 - x0) * a.grow / 2 + 2, (y1 - y0) * a.grow / 2 + 2
            if segs is not None and CLASSES[c] != "person":
                m = (segs[i] > 0.5).astype(np.uint8)
                r_ = int(max(gx, gy))
                m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ + 1, 2 * r_ + 1)))
                mask |= m
            else:  # people: the whole box, so a face is never left out by a loose outline
                mask[max(0, int(y0 - gy)):int(y1 + gy) + 1, max(0, int(x0 - gx)):int(x1 + gx) + 1] = 1
        if n_obj:
            img = blur_region(img, mask)
            cv2.imwrite(f, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            worst.append((n_person, float(mask.mean()), f))
        stats.append(n_obj)
        if n % 100 == 0:
            print(f"{n}/{len(rows)} images", flush=True)
    print(f"{len(stats)} images, {sum(1 for s in stats if s)} with blurred regions; objects: {per_class}")
    if a.sheet and worst:
        worst.sort(reverse=True)
        pick = [f for _, _, f in worst[:12]]   # frames with the most people first
        tiles = [cv2.resize(cv2.imread(f), (480, 300)) for f in pick]
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
        sheet = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)])
        cv2.imwrite(a.sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        print("contact sheet:", a.sheet)


if __name__ == "__main__":
    main()
