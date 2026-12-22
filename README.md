# HD-map labeling

Builds a lane-level HD map from one drive (7 cameras + Ouster OS1-128), lets you check and correct
it in a browser and exports it in the **Argoverse 2 vector-map format**.

This copy is set up for the recording `20261125_125612`. The code reads the recording from the
folder that contains `hdmap_labeling/`; set `REC_DIR` to use another recording folder.

## Quick start: review the map

```bash
cd /home/adas/Desktop/ImageNetTraining/20261125_125612/hdmap_labeling
python3 tool/server.py
```

Open <http://127.0.0.1:8765> and press **?** for all controls.

- **Save** writes `output/hdmap_edit.json` and keeps a dated copy in `output/history/`.
- **Export AV2** writes `output/export/`.

## Rebuild the automatic map

```bash
./run_all.sh            # about 10 min on an RTX 4080; logs in output/logs/
```

**Requirements**
- Python 3 with `numpy`, `scipy`, `opencv-python`, `torch`, `kiss-icp`, `open3d`, `flask` and `matplotlib`.
- YOLOPv2 weights at `~/YOLOPv2/data/weights/yolopv2.pt`.

Rebuilding overwrites `output/hdmap_auto.json` and the AV2 files in `output/export/`. Your edits in
`hdmap_edit.json` are kept; press **Export AV2** again afterwards.

## Steps

| Step | Script | What it does |
|---|---|---|
| 1 | `s1_odometry.py`, `s1b_loop_closure.py` | LiDAR odometry (KISS-ICP) and loop closure |
| 2 | `s2_ground_map.py` | Road surface, reflectivity and height maps (5 cm) |
| 3 | `s3a_ego_masks.py`, `s3b_camera_bev.py` | Vehicle masks, camera time sync, camera orthophoto, YOLOPv2 lane and road maps |
| 4 | `s4a`–`s4d` | Paint, crosswalks and stop lines, lane lines, curbs |
| 5 | `s5_build_map.py` | Lanes, centre lines, topology, intersections |
| 6 | `s7_qa.py`, `s6_export.py`, `s8_camera_check.py` | Checks, AV2 export, labels drawn on camera images |

`run_all.sh` runs steps 1–6. After review, these run by hand:

```bash
python3 s9_refine.py           # carry your edits into the rest of the map -> output/hdmap_refined.json
                               #   (--apply: update hdmap_edit.json itself; the old one goes to output/history/)
python3 s10_export_3d.py       # 3D lines for a LiDAR viewer -> output/export/hdmap3d_<time>/
python3 s11_package.py         # zip the current version -> output/export/hdmap_20261125_125612_<time>.zip
```

`s11_package.py` needs fresh exports from `s6_export.py` and `s10_export_3d.py` on the same `hdmap_edit.json`.

## What is labeled

Lane lines (solid or dashed, white or yellow, single or double), road edges and curbs, lanes with
centre lines and topology, crosswalks, stop lines and intersections with connector lanes.

## Review in five steps

1. **Run QA**, then press **N** to step through the issues, warnings first.
2. Click an element. The camera panel jumps to the best frame with the labels drawn on it. **[ ]** steps through frames.
3. Fix lane lines. **G** snaps nearby lane edges onto a corrected line; **C** recomputes the centre line.
4. Link lanes with **L**. Draw missing lanes with **+Lane**.
5. Mark elements reviewed with **R**, then **Save** and **Export AV2**.

To draw, hold and drag along the paint, or click points and press **Enter**. **Backspace** removes
the last point and **Esc** cancels.

## Outputs (`output/`)

| File | Contents |
|---|---|
| `hdmap_auto.json` | Automatic map |
| `hdmap_edit.json` | Your corrected map |
| `export/` | AV2 map (`log_map_archive_*.json`) and extras (`extras_*.json`: stop lines, intersections, lines) |
| `qa_report.json` | QA findings |
| `camera_check/` | Labels drawn on camera images |
| `poses.npz` | LiDAR pose of every scan |
| `time_offsets.json` | Camera-to-LiDAR clock offsets |

**Coordinates:** metres in the LiDAR frame of the first scan (x forward, y left, z up). The drive
has no GPS, so the map is not georeferenced.

## Known limitations

- Side streets seen only from the cross street may have no lanes or turn connectors.
- Angled parking and driveways can add a wide extra lane or a gap. QA flags these.
- Distant yellow lines may be labeled white.
- The parking lot at the start is one unmarked lane; stalls are not labeled.
