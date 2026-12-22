# HD map for the 3D LiDAR view: recording 20261125_125612

| file | what it is |
|---|---|
| `hdmap3d.json` | every map element as a 3D polyline or polygon, grouped into layers, with id, attributes and an RGB colour |
| `hdmap3d.ply` | the same lines as a PLY line set with coloured edges (Open3D `read_line_set`, CloudCompare, MeshLab …) |
| `poses.csv` | for every LiDAR scan: `scan_index, ros_stamp_ns, wall_time_ns, T_map_from_calib` (4×4, row-major) |
| `hdmap_overlay.py` | loader that puts the map into the LiDAR frame of any scan or timestamp (needs only numpy; Open3D is optional) |
| `log_map_archive_*.json`, `extras_*.json` | the same map in Argoverse 2 format (lane segments, crossings, drivable areas, plus stop lines and intersections) |

## Layers (`hdmap3d.json` → `layers`)

* `lane_line`: painted lines. `mark_type` is the AV2 type (SOLID_WHITE, DASHED_WHITE, DOUBLE_SOLID_YELLOW, …).
* `curb`: road edges. Mark type CURB, or VIRTUAL_EDGE where a driveway is bridged.
* `parking_edge`
* `lane_centerline`: one per lane, with successors / predecessors / neighbours, direction and width. `is_intersection` marks turn lanes inside intersections.
* `lane_boundary`: left and right edge of every lane, including turn lanes.
* `crosswalk`: closed polygon, plus AV2 `edge1` / `edge2`.
* `stop_line`
* `intersection`: closed outline polygon, plus its turn-lane, crosswalk and stop-line ids.

## Frames

* **map**: the frame all points are stored in. It is the Ouster *calibration* frame (x forward, y left, z up) of LiDAR scan 0, in metres. z is the road surface. The map is **not georeferenced**, because the recording has no GPS.
* **calib**: calibration frame of a given scan. `X_map = T_map_from_calib(scan) @ X_calib`, from `poses.csv`. These are LiDAR odometry poses with loop closure; consecutive scans agree to about 3 cm.
* **os_lidar**: frame of the raw `.pcd` points. `X_calib = T_calib_from_os_lidar @ X_os_lidar`, with the matrix given in `hdmap3d.json` (a 180° turn about z and +0.038 m in z).

To draw the map over scan *k* in the frame your viewer uses for the points:

```python
from hdmap_overlay import HDMapOverlay
m = HDMapOverlay("path/to/this/folder")
for pl in m.polylines(frame="os_lidar", scan=k, max_range=80):     # or ros_ns=<header stamp>
    viewer.add_polyline(pl["points"], color=pl["color"])            # (N,3) in metres
```

To check it quickly in Open3D: `python3 hdmap_overlay.py --scan 1000 --pcd <recording>/lidar/001000.pcd --show`

**ROS 2 / RViz:** publish each polyline as a `visualization_msgs/Marker` LINE_STRIP with `frame_id: map`. For each scan, publish the TF `map → os_lidar` = `T_map_from_calib(scan) @ T_calib_from_os_lidar`, or transform the points with `polylines(frame="os_lidar", ...)` and publish them in the sensor frame.

**Live driving (not this recording):** the poses only exist for this drive. On a new drive the car first has to be localised in this map frame, e.g. by registering the live LiDAR scans against this drive's point clouds.
