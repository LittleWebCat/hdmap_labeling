#!/usr/bin/env bash
# Full auto-labelling pipeline for the 20261125_125612 recording.
# ~10 min on the RTX 4080 box. Outputs land in hdmap_labeling/output/.
set -euo pipefail
cd "$(dirname "$0")"
PY="python3 -W ignore"
mkdir -p output/logs
$PY s1_odometry.py        | tee output/logs/s1.log     # KISS-ICP LiDAR odometry over all 4373 scans
$PY s1b_loop_closure.py   | tee output/logs/s1b.log    # pose graph: close the loop (drive returns to start)
$PY s2_ground_map.py      | tee output/logs/s2.log     # deskew + road surface + 5 cm reflectivity BEV
$PY s3a_ego_masks.py      | tee output/logs/s3a.log    # hood / trunk masks
$PY s3b_camera_bev.py     | tee output/logs/s3b.log    # cam<->lidar time sync, RGB orthophoto, YOLOPv2 lane/road BEV
$PY s4a_paint.py          | tee output/logs/s4a.log    # fused paint evidence
$PY -c "import sys; sys.path.insert(0,'.'); import numpy as np; from frenet import *; import s2_ground_map as s2; \
r=RefLine(s2.load_poses()); g=grid(); p=np.load('output/bev/paint.npy').astype(np.float32); \
st,_=sample_strip(p,g,0.05,r); np.save('output/strip_paint.npy',st.astype(np.float16)); \
import s4d_curbs as C; H,Gr=C.height_strips(r,g); np.save('output/strip_height.npy',H); np.save('output/strip_height_grad.npy',Gr.astype(np.float16))"
$PY s4c_crosswalks.py     | tee output/logs/s4c.log    # crosswalks + stop lines
$PY s4b_lines.py          | tee output/logs/s4b.log    # continuous lane-line tracks (solid/dashed, white/yellow, double)
$PY s4d_curbs.py          | tee output/logs/s4d.log    # curbs / road edges
$PY s5_build_map.py       | tee output/logs/s5.log     # lanes, centrelines, topology, intersections, connectors
$PY s7_qa.py output/hdmap_auto.json | tee output/logs/s7.log
$PY s6_export.py output/hdmap_auto.json
$PY s8_camera_check.py output/hdmap_auto.json
echo "done. review with:  python3 tool/server.py  ->  http://127.0.0.1:8765"
