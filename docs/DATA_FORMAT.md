# Recording format

A recording is one folder with one drive: LiDAR scans, optional camera images, and a `rig.json` that
describes the sensors. Any number of cameras works, including none.

```
my_drive/
  rig.json                 the sensors (below)
  lidar.csv                one row per LiDAR scan
  lidar/                   the scans (.pcd, .bin or .npy)
  cameras.csv              one row per camera image (not needed without cameras)
  cameras/<camera>/        the images (.jpg or .png)
  calibration/             camera intrinsics and extrinsics (or put them in rig.json)
  hdmap_output/            created by hdmap.py: maps, rasters, exports, logs
```

## The quick way: `hdmap.py init`

```bash
python3 hdmap.py init my_drive
```

If the scans and images are **named by their time stamp in nanoseconds**
(`lidar/1700000000123456789.pcd`, `cameras/front/1700000000150000000.jpg`), `init` writes `lidar.csv`,
`cameras.csv` and a `rig.json` with one camera per folder under `cameras/`. You then:

1. set the LiDAR fields in `rig.json` (rate, intensity field, mounting);
2. add the camera calibration;
3. run `python3 hdmap.py check my_drive` until it reports OK.

Recordings from the MiLa recorder (`meta.json` + `calibration/all_cameras_*.json`) need no editing:
`init` reads everything from them.

## rig.json

A complete example with two cameras:

```json
{
 "name": "my_drive",
 "lidar": {
  "index": "lidar.csv",
  "rate_hz": 10,
  "deskew": "none",
  "intensity_field": "intensity",
  "to_sensor_frame": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
 },
 "camera_index": "cameras.csv",
 "calibration": {"intrinsics": "calibration/intrinsics.json", "extrinsics": "calibration/extrinsics.json"},
 "cameras": [
  {"name": "front", "main": true, "ego_mask": [[[0, 900], [1920, 900], [1920, 1080], [0, 1080]]]},
  {"name": "rear", "weight": 0.8}
 ]
}
```

| Field | Default | Meaning |
|---|---|---|
| `name` | folder name | Used in export file names |
| `lidar.index` | `lidar.csv` | The scan list |
| `lidar.rate_hz` | 10 | Scans per second |
| `lidar.deskew` | `none` | Motion compensation inside a scan: `ouster` (per-point time from the azimuth, for Ouster sensors) or `none` |
| `lidar.intensity_field` | `intensity` | The point field used to find road paint. Ouster: `reflectivity` |
| `lidar.to_sensor_frame` | identity | 4×4 matrix from the point files' frame to the sensor frame the pipeline uses: **x forward, y left, z up**, origin at the LiDAR |
| `camera_index` | `cameras.csv` | The image list |
| `calibration.intrinsics`, `.extrinsics` | none | Calibration files (below) |
| `cameras` | `[]` | One entry per camera (below). Leave it empty for a LiDAR-only map |

Camera entries:

| Field | Default | Meaning |
|---|---|---|
| `name` | required | Short name; images live in `cameras/<name>/` by convention |
| `index_name` | `name` | The value in the `camera` column of `cameras.csv` |
| `calib` | `name` | The key of this camera in the calibration files |
| `use` | `true` | `false`: show the camera in the review tool, but do not use it for the map (e.g. a narrow camera that duplicates another) |
| `weight` | 1.0 | How much its colour and lane detections count, compared with the other cameras |
| `main` | first used camera with the highest weight | The camera that sets the key frames and the review tool's default view. One camera only |
| `ego_mask` | none | Pixel polygons `[[x, y], ...]` covering the car's own body (hood, trunk) in full-resolution images |
| `ego_mask_image` | none | Or a PNG the size of the image, non-zero on the car body |
| `time_offset_s` | estimated | Fixed camera-to-LiDAR time offset. Without it, `run` estimates the offset in ±0.2 s |
| `K`, `D`, `width`, `height`, `T_cam_lidar` | none | Calibration inline, instead of the calibration files |

## lidar.csv

| Column | Required | Meaning |
|---|---|---|
| `index` | yes | Scan number, increasing |
| `ros_stamp_ns` (or `stamp_ns`) | yes | Scan time in ns (the start of the sweep). Must be on the same clock as the camera times |
| `wall_time_ns` | no | Logger time, kept in the exports |
| `file` | no | Path of the scan, relative to the recording. Default `lidar/<index as 6 digits>.pcd` |

Point files:

* `.pcd`: `DATA binary` or `DATA ascii`, with fields `x y z` and the intensity field. `binary_compressed` is not read.
* `.bin`: KITTI layout, float32 `x y z intensity`.
* `.npy`: a structured array with named fields, or an N×3 / N×4 float array (`x y z [intensity]`).

## cameras.csv

| Column | Required | Meaning |
|---|---|---|
| `camera` | yes | The camera's `index_name` |
| `wall_time_ns` (or `stamp_ns`) | yes | Exposure time in ns, on the LiDAR's clock (an offset of up to ±0.2 s is estimated) |
| `file` | yes | Image path, relative to the recording |
| `index` | no | Frame number |

## Calibration files

```json
// intrinsics.json
{"cameras": {"front": {"camera_matrix": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                       "dist_coeffs": [k1, k2, p1, p2, k3],
                       "image_width": 1920, "image_height": 1080}}}
// extrinsics.json
{"cameras": {"front": {"T_cam_lidar": [[...4x4...]]}}}
```

* `dist_coeffs` is the OpenCV pinhole model (k1 k2 p1 p2 k3); missing terms are zero. Fisheye models are not supported.
* `T_cam_lidar` maps a point from the LiDAR sensor frame (after `to_sensor_frame`) into the camera frame
  (x right, y down, z forward).
* The image size in the calibration must match the image files; `hdmap.py check` tests this.

## What the method expects from the drive

* A roof-mounted LiDAR that sees the road surface out to about 20 m. The paint thresholds were tuned on
  Ouster reflectivity; other sensors' intensity may need different thresholds in `s4a_paint.py`.
* No GPS is needed: the map is built in the frame of the first scan. A drive that returns to its start
  gets a loop closure.
* Cameras are optional. Without them the map comes from LiDAR alone and every painted line is labeled white,
  because the colour comes from the cameras.
