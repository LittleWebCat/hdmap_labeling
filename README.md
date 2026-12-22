# Demo data

`demo_intersection.zip` is a review-only example for the HD-map labeling tool on the `main` branch: one
intersection of a 1 km drive, with the map, its rasters and 121 frames from each of 7 cameras (half size).
People and vehicles in the camera images are blurred (tools/blur_people_vehicles.py on the main branch).
It has no LiDAR scans, so it can be opened and edited but not rebuilt.

Do not check this branch out by hand. From the code (`main` branch) run:

```bash
python3 hdmap.py demo
```

That downloads this branch (needs Git LFS), unpacks the zip into `demo/` and opens the review tool.
