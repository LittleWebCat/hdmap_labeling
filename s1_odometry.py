"""Step 1: LiDAR odometry (KISS-ICP) over every scan -> poses.npz.

Poses are T_world_sensor (4x4) for each scan, sensor = LiDAR sensor frame of the rig
(x forward, y left, z up). World = sensor frame of scan 0. Pose refers to the
mid-scan time (KISS-ICP deskews to s = 0.5).
"""
import os
import sys
import time

import numpy as np
from kiss_icp.config import KISSConfig
from kiss_icp.kiss_icp import KissICP

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT, lidar_index, rig, scan_period, scan_times, scan_xyz  # noqa: E402,F401


def main():
    os.makedirs(OUT, exist_ok=True)
    idx, ros, wall = lidar_index()
    cfg = KISSConfig()
    cfg.data.max_range = 90.0
    cfg.data.min_range = 3.0
    cfg.data.deskew = rig()["lidar"]["deskew"] != "none"
    cfg.mapping.voxel_size = 0.6
    cfg.mapping.max_points_per_voxel = 20
    odo = KissICP(cfg)
    poses = np.zeros((len(idx), 4, 4))
    t0 = time.time()
    for n, k in enumerate(idx):
        p = scan_xyz(n)
        ts = scan_times(p)
        odo.register_frame(p, ts)
        poses[n] = odo.last_pose
        if n % 200 == 0:
            v = np.linalg.norm(odo.last_delta[:3, 3]) / scan_period()
            print(f"{n}/{len(idx)} pos={poses[n][:3, 3].round(2)} v~{v:.1f}m/s {time.time() - t0:.0f}s", flush=True)
    np.savez(os.path.join(OUT, "poses_kiss.npz"), poses=poses, index=idx, ros_ns=ros, wall_ns=wall)
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
