# HD-map labeling

Build a lane-level HD map from one drive, check and correct it in your browser, and export it in the
**Argoverse 2 vector-map format** or as 3D lines.

* **Input:** LiDAR scans and, optionally, any number of calibrated cameras. No GPS needed.
* **Output:** lane lines (solid/dashed, white/yellow, single/double), curbs and road edges, lanes with centre
  lines and topology, crosswalks, stop lines and intersections with turn lanes.

## Try it in two minutes

A small example (one intersection, 7 cameras, about 80 MB) opens in the review tool without a GPU:

```bash
git clone git@github.com:MiLa2027/MiLaAnnotate.git
cd MiLaAnnotate
pip install -r requirements.txt
python3 hdmap.py demo
```

`demo` downloads the example into `demo/` (it needs [Git LFS](https://git-lfs.com)) and opens
<http://127.0.0.1:8765>. Press **?** in the page for all controls.

## Use your own drive

```bash
python3 hdmap.py init   /data/my_drive     # describe the sensors: writes /data/my_drive/rig.json
python3 hdmap.py check  /data/my_drive     # finds missing files, wrong image sizes, clock problems
python3 hdmap.py run    /data/my_drive     # automatic map, about 10 min per km on an RTX 4080
python3 hdmap.py review /data/my_drive     # check and correct it in the browser
python3 hdmap.py export /data/my_drive     # Argoverse 2 + 3D export of your corrected map
```

The recording format and every `rig.json` field are explained in [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).
In short: a `lidar.csv` and a `cameras.csv` list the scans and images with their time stamps, and
`rig.json` says which cameras there are and where the calibration is. If your files are named by time stamp,
`init` writes the lists for you.

Results go to `<recording>/hdmap_output/`; add `--out <folder>` to any command to put them elsewhere.

### Requirements

* Python 3.10 or newer and the packages in `requirements.txt` (`pip install -r requirements.txt`).
* For `run` with cameras: the YOLOPv2 lane model (MIT license, 156 MB). Download
  [yolopv2.pt](https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt) into `weights/`,
  or pass `--yolop <path>`.
* An NVIDIA GPU is strongly recommended for `run`; the review tool needs none.

### Any number of cameras

Each camera is one entry in `rig.json`. Per camera you can choose:

* whether it is used for the map or only shown in the review tool;
* its weight against the other cameras;
* which camera is the main one;
* a mask for the car's hood or trunk.

With no cameras the map comes from the LiDAR alone. Every painted line is then labeled white, because the
colour comes from the cameras.

## Pipeline

`python3 hdmap.py run <recording>` runs these steps. Use `--list` to see them, `--from <step>` to resume
after a failure and `--only <step>` to rerun one. Logs are in `hdmap_output/logs/`.

| Step | Script | What it does |
|---|---|---|
| `odometry`, `loop` | `s1_odometry.py`, `s1b_loop_closure.py` | LiDAR odometry (KISS-ICP) and loop closure |
| `ground` | `s2_ground_map.py` | Road surface, reflectivity and height maps (5 cm) |
| `masks`, `cameras` | `s3a_ego_masks.py`, `s3b_camera_bev.py` | Car-body masks, camera time sync, colour orthophoto, YOLOPv2 lane and road maps |
| `paint` … `curbs` | `s4a`–`s4d` | Paint, crosswalks and stop lines, lane lines, curbs |
| `build` | `s5_build_map.py` | Lanes, centre lines, topology, intersections |
| `qa`, `export`, `check` | `s7_qa.py`, `s6_export.py`, `s8_camera_check.py` | Checks, AV2 export, labels drawn on camera images |

## Review in five steps

1. **Run QA**, then press **N** to step through the issues, warnings first.
2. Click an element. The camera panel jumps to the best frame with the labels drawn on it. **[ ]** steps through frames.
3. Fix lane lines. **G** snaps nearby lane edges onto a corrected line; **C** recomputes the centre line.
4. Link lanes with **L**. Draw missing lanes with **+Lane**.
5. Mark elements reviewed with **R**, then **Save** and **Export AV2**.

To draw, hold and drag along the paint, or click points and press **Enter**. **Backspace** removes
the last point and **Esc** cancels.

**Save** writes `hdmap_edit.json` and keeps a dated copy in `history/`. Rerunning `run` never overwrites
your edits. After larger edits, `python3 hdmap.py refine <recording>` rebuilds the lanes, turn lanes and
intersection outlines around them (`--apply` writes the result back into `hdmap_edit.json`).

## Outputs (`hdmap_output/`)

| File | Contents |
|---|---|
| `hdmap_auto.json` | Automatic map |
| `hdmap_edit.json` | Your corrected map |
| `export/` | AV2 map (`log_map_archive_*.json`), extras AV2 has no slot for (`extras_*.json`: stop lines, intersections, lines) and the 3D export (`hdmap3d_*/`) |
| `qa_report.json` | QA findings |
| `camera_check/` | Labels drawn on camera images |
| `poses.npz` | LiDAR pose of every scan |
| `time_offsets.json` | Camera-to-LiDAR clock offsets |

`python3 hdmap.py export <recording> --zip` packs the corrected map, its exports, the poses and a
loader script into one zip to hand on.

**Coordinates:** metres in the LiDAR frame of the first scan (x forward, y left, z up). The map is not
georeferenced.

## Known limitations

* Side streets seen only from the cross street may have no lanes or turn connectors.
* Angled parking and driveways can add a wide extra lane or a gap. QA flags these.
* Distant yellow lines may be labeled white.
* Parking lots are one unmarked lane; stalls are not labeled.
* Thresholds were tuned on an Ouster OS1-128 at 20 Hz; other LiDARs may need tuning (see docs/DATA_FORMAT.md).

## Making a demo from your own map

```bash
python3 tools/make_demo.py <recording> --center X Y --size 200 --out demo_intersection
```

This cuts one area of a finished map, with the camera frames that see it, into a small review-only
recording and a zip. X Y are map coordinates, which the review tool shows under the cursor.

Before you publish camera images, blur people and vehicles (faces, licence plates):

```bash
pip install ultralytics
python3 tools/blur_people_vehicles.py demo_intersection --model yolo11x-seg.pt --sheet check.jpg
```

It rewrites the images in place, so run it on the demo folder, not on your recording, and zip the folder
again afterwards. Look at `check.jpg` and a few frames yourself: automatic detection can miss things.

## License

The code is released under the [MIT License](LICENSE).

It relies on other open-source projects, which keep their own licenses: the YOLOPv2 lane model (MIT,
downloaded separately), KISS-ICP (MIT), Open3D (MIT), PyTorch (BSD-3-Clause), OpenCV (Apache 2.0),
Flask (BSD-3-Clause), NumPy and SciPy (BSD-3-Clause) and Matplotlib (Matplotlib license).
The demo data (camera images and map of one drive) is provided for trying the tool only.
