"""Step 1b: close the loop (end of drive revisits the start) with a pose graph.
Odometry edges between consecutive scans + ICP loop edges between late and
early scans that are within 15 m -> output/poses.npz"""
import os
import sys

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from common import OUT, scan_xyz  # noqa: E402


def cloud(k):
    p = scan_xyz(k)
    r = np.linalg.norm(p, axis=1)
    p = p[(r > 3) & (r < 60)]
    c = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(p)).voxel_down_sample(0.2)
    c.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=1.0, max_nn=30))
    return c


def icp(src, dst, T0):
    for th in (3.0, 1.0, 0.4):
        res = o3d.pipelines.registration.registration_icp(
            src, dst, th, T0, o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80))
        T0 = res.transformation
    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(src, dst, 0.4, T0)
    return T0, res.fitness, res.inlier_rmse, info


def main():
    d = dict(np.load(os.path.join(OUT, "poses_kiss.npz")))
    P = d["poses"]
    n = len(P)
    t = P[:, :3, 3]
    # loop candidates: late scans near early scans (time gap > 60 s = 1200 scans)
    early = np.arange(0, n // 3)
    tree = cKDTree(t[early, :2])
    pairs = []
    for k in range(n // 2, n, 15):
        dd, ii = tree.query(t[k, :2])
        if dd < 15:
            pairs.append((int(early[ii]), k))
    print("loop candidates", len(pairs))
    graph = o3d.pipelines.registration.PoseGraph()
    for k in range(n):
        graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(P[k]))
    odo_info = np.diag([1e4, 1e4, 1e4, 2e3, 2e3, 2e3])  # rot (rad) then trans (m)
    for k in range(n - 1):
        rel = np.linalg.inv(P[k]) @ P[k + 1]
        graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(k + 1, k, rel, odo_info, uncertain=False))
    nloop = 0
    cache = {}
    for i, j in pairs:
        ci = cache.setdefault(i, cloud(i))
        cj = cloud(j)
        T0 = np.linalg.inv(P[i]) @ P[j]
        T, fit, rmse, info = icp(cj, ci, T0)
        ok = fit > 0.6 and rmse < 0.2
        print(f"loop {i}<-{j} fit={fit:.2f} rmse={rmse:.3f} corr={np.round(T[:3, 3] - T0[:3, 3], 2)} {'OK' if ok else 'skip'}")
        if ok:
            graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(j, i, T, info, uncertain=True))
            nloop += 1
    opt = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=0.4, edge_prune_threshold=0.25, reference_node=0)
    o3d.pipelines.registration.global_optimization(
        graph, o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(), opt)
    Pn = np.array([nd.pose for nd in graph.nodes])
    shift = np.linalg.norm(Pn[:, :3, 3] - P[:, :3, 3], axis=1)
    print("loop edges", nloop, "max pose shift", shift.max().round(3))
    d["poses"] = Pn
    np.savez(os.path.join(OUT, "poses.npz"), **d)


if __name__ == "__main__":
    main()
