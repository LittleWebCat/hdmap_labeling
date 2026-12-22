#!/usr/bin/env python3
"""hdmap: build, review and export a lane-level HD map from one drive (LiDAR + any number of cameras).

  python3 hdmap.py demo                  download a small example and open it in the review tool
  python3 hdmap.py init   <recording>    describe the sensors: write <recording>/rig.json, then check it
  python3 hdmap.py check  <recording>    check the recording and the tools before a run
  python3 hdmap.py run    <recording>    build the automatic map (about 10 min for a 1 km drive on a GPU)
  python3 hdmap.py review <recording>    open the review tool in the browser
  python3 hdmap.py refine <recording>    carry your edits into the rest of the map
  python3 hdmap.py export <recording>    write the Argoverse 2 and 3D exports (--zip: one zip to share)

Results go to <recording>/hdmap_output (--out to change). Run any command with -h for its options.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import webbrowser

HERE = os.path.dirname(os.path.abspath(__file__))

# name, script and arguments, what it does
STEPS = [
    ("odometry", ["s1_odometry.py"], "LiDAR odometry (KISS-ICP)"),
    ("loop", ["s1b_loop_closure.py"], "loop closure"),
    ("ground", ["s2_ground_map.py"], "road surface, reflectivity and height maps"),
    ("masks", ["s3a_ego_masks.py"], "car-body masks for the cameras"),
    ("cameras", ["s3b_camera_bev.py"], "camera time sync, colour orthophoto, YOLOPv2 lane and road maps"),
    ("paint", ["s4a_paint.py"], "paint evidence from LiDAR and cameras"),
    ("strips", ["s4_strips.py"], "rasters resampled along the drive"),
    ("crosswalks", ["s4c_crosswalks.py"], "crosswalks and stop lines"),
    ("lines", ["s4b_lines.py"], "lane lines"),
    ("curbs", ["s4d_curbs.py"], "curbs and road edges"),
    ("build", ["s5_build_map.py"], "lanes, centre lines, topology and intersections"),
    ("qa", ["s7_qa.py", "{out}/hdmap_auto.json"], "automatic checks"),
    ("export", ["s6_export.py", "{out}/hdmap_auto.json"], "Argoverse 2 export"),
    ("check", ["s8_camera_check.py", "{out}/hdmap_auto.json"], "labels drawn on camera images"),
]
NAMES = [s[0] for s in STEPS]


def setup(args):
    """Point the pipeline at the recording and output folder (read by common.py) and return them."""
    rec = os.path.abspath(args.recording)
    if not os.path.isdir(rec):
        sys.exit(f"recording folder not found: {rec}")
    os.environ["HDMAP_REC"] = rec
    if getattr(args, "out", None):
        os.environ["HDMAP_OUT"] = os.path.abspath(args.out)
    if getattr(args, "yolop", None):
        os.environ["HDMAP_YOLOP"] = os.path.abspath(args.yolop)
    sys.path.insert(0, HERE)
    import common
    return rec, common


def py(script, *a, log=None, env=None):
    """Run one pipeline script; stream its output and copy it to `log`. Returns the exit code."""
    cmd = [sys.executable, "-W", "ignore", os.path.join(HERE, script), *a]
    p = subprocess.Popen(cmd, cwd=HERE, env=env or os.environ, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, bufsize=1)
    f = open(log, "w") if log else None
    for line in p.stdout:
        sys.stdout.write("  " + line)
        if f:
            f.write(line)
    p.wait()
    if f:
        f.close()
    return p.returncode


# ------------------------------------------------------------------ init
def dump_json(obj, path):
    """JSON with one line per camera field; number lists and point lists stay on one line."""
    def flat(o):
        return isinstance(o, list) and all(not isinstance(x, (dict, list)) or flat(x) for x in o)

    def w(o, ind):
        pad = " " * ind
        if isinstance(o, dict):
            items = [f'{pad} {json.dumps(k)}: {w(v, ind + 1).lstrip()}' for k, v in o.items()]
            return pad + "{\n" + ",\n".join(items) + "\n" + pad + "}"
        if isinstance(o, list) and not flat(o):
            return pad + "[\n" + ",\n".join(w(x, ind + 1) for x in o) + "\n" + pad + "]"
        return pad + json.dumps(o)
    with open(path, "w") as f:
        f.write(w(obj, 0) + "\n")


def scan_layout(rec):
    """Rig for a plain folder layout: lidar/<stamp_ns>.pcd|.bin and cameras/<name>/<stamp_ns>.jpg|.png.
    Writes lidar.csv and cameras.csv when they are missing. Returns (rig, notes)."""
    import csv
    notes = []
    ldir = os.path.join(rec, "lidar")
    if not os.path.exists(os.path.join(rec, "lidar.csv")):
        files = sorted(f for f in os.listdir(ldir) if f.endswith((".pcd", ".bin", ".npy"))) if os.path.isdir(ldir) else []
        if not files:
            sys.exit(f"no lidar.csv and no point clouds in {ldir}. See docs/DATA_FORMAT.md.")
        try:
            stamps = [int(os.path.splitext(f)[0]) for f in files]
        except ValueError:
            sys.exit(f"{ldir}: name the files by their time stamp in ns (e.g. 1700000000123456789.pcd), "
                     "or write lidar.csv yourself (docs/DATA_FORMAT.md)")
        order = sorted(range(len(files)), key=lambda i: stamps[i])
        with open(os.path.join(rec, "lidar.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "ros_stamp_ns", "wall_time_ns", "file"])
            for n, i in enumerate(order):
                w.writerow([n, stamps[i], stamps[i], f"lidar/{files[i]}"])
        notes.append(f"wrote lidar.csv ({len(files)} scans)")
    cdir = os.path.join(rec, "cameras")
    names = sorted(d for d in os.listdir(cdir) if os.path.isdir(os.path.join(cdir, d))) if os.path.isdir(cdir) else []
    if names and not os.path.exists(os.path.join(rec, "cameras.csv")):
        rows = []
        for c in names:
            for fn in os.listdir(os.path.join(cdir, c)):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    try:
                        rows.append((c, int(os.path.splitext(fn)[0]), f"cameras/{c}/{fn}"))
                    except ValueError:
                        sys.exit(f"{cdir}/{c}: name images by their time stamp in ns, or write cameras.csv yourself")
        rows.sort(key=lambda r: (r[0], r[1]))
        with open(os.path.join(rec, "cameras.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["camera", "index", "wall_time_ns", "file"])
            n = {}
            for c, t, fn in rows:
                w.writerow([c, n.setdefault(c, 0), t, fn])
                n[c] += 1
        notes.append(f"wrote cameras.csv ({len(rows)} images from {len(names)} cameras)")
    with open(os.path.join(rec, "lidar.csv")) as f:
        st = sorted(int(r.get("ros_stamp_ns") or r["stamp_ns"]) for r in csv.DictReader(f))
    gaps = sorted(b - a for a, b in zip(st, st[1:]) if b > a)
    rate = round(1e9 / gaps[len(gaps) // 2], 1) if gaps else 10.0
    rig = dict(
        name=os.path.basename(os.path.normpath(rec)),
        lidar=dict(index="lidar.csv", rate_hz=rate, deskew="none", intensity_field="intensity",
                   to_sensor_frame=[[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]),
        camera_index="cameras.csv",
        calibration=dict(intrinsics="calibration/intrinsics.json", extrinsics="calibration/extrinsics.json"),
        cameras=[dict(name=c) for c in names],
    )
    notes.append(f"LiDAR rate measured from the time stamps: {rate} Hz")
    notes.append("check lidar.intensity_field and lidar.to_sensor_frame (x forward, y left, z up) in rig.json")
    if names:
        notes.append("put each camera's intrinsics and T_cam_lidar in calibration/ (format: docs/DATA_FORMAT.md)")
    return rig, notes


def cmd_init(args):
    rec, common = setup(args)
    f = os.path.join(rec, "rig.json")
    if os.path.exists(f) and not args.force:
        print(f"{f} already exists (use --force to replace it). Checking it:\n")
        return cmd_check(args)
    rig = common.rig_from_recorder(rec)
    if rig is not None:
        notes = ["derived from meta.json and calibration/ (MiLa recorder layout)"]
        intr = json.load(open(os.path.join(rec, rig["calibration"]["intrinsics"])))["cameras"]
        fov = {c["name"]: intr.get(c["calib"], {}).get("fov_horizontal_deg", 0) for c in rig["cameras"]}
        front = [c for c in rig["cameras"] if "front" in c["name"]] or rig["cameras"]
        if front:  # main camera: the widest front camera
            max(front, key=lambda c: fov[c["name"]])["main"] = True
    else:
        rig, notes = scan_layout(rec)
    dump_json(rig, f)
    print(f"wrote {f}")
    for n in notes:
        print("  -", n)
    print("Edit rig.json if needed (docs/DATA_FORMAT.md explains every field), then:\n")
    return cmd_check(args)


# ------------------------------------------------------------------ check
def cmd_check(args):
    rec, common = setup(args)
    import numpy as np
    problems, warnings = [], []
    try:
        rig = common.rig()
    except (common.RigError, KeyError, ValueError) as e:
        sys.exit(f"rig.json: {e}")
    src = "rig.json" if os.path.exists(os.path.join(rec, "rig.json")) else "derived from meta.json (no rig.json)"
    print(f"recording  {rec}\n  rig      {src}, name {rig['name']}\n  output   {common.OUT}")

    # LiDAR
    if rig.get("review_only"):
        print("lidar      not included: review-only recording (hdmap.py review works, run does not)")
    ros = None
    try:
        idx, ros, _ = common.lidar_index()
        if rig.get("review_only"):
            raise StopIteration
        dt = np.diff(ros) * 1e-9
        rate = 1 / np.median(dt) if len(dt) else 0
        p, refl, _ = common.scan_xyz(len(idx) // 2, with_attr=True)
        a = common.read_points(common.rec_path(common._scan_files()[0]))
        print(f"lidar      {len(idx)} scans over {(ros[-1] - ros[0]) * 1e-9:.0f} s, {rate:.1f} Hz measured, "
              f"{len(p)} points in the middle scan, fields {', '.join(a.dtype.names)}")
        if abs(rate - rig["lidar"]["rate_hz"]) > 0.2 * rig["lidar"]["rate_hz"]:
            warnings.append(f"lidar.rate_hz is {rig['lidar']['rate_hz']} but scans arrive at {rate:.1f} Hz")
        if rig["lidar"]["intensity_field"] not in a.dtype.names:
            problems.append(f"lidar.intensity_field {rig['lidar']['intensity_field']!r} is not a field of the "
                            f"point files ({', '.join(a.dtype.names)})")
        if np.median(p[:, 2]) > 0.5:
            warnings.append("most points are above the sensor: check lidar.to_sensor_frame (z must point up)")
    except StopIteration:
        pass
    except Exception as e:  # noqa: BLE001
        problems.append(f"lidar: {e}")

    # cameras
    cams = rig["cameras"]
    print(f"cameras    {len(cams)} in the rig, {sum(c['use'] for c in cams)} used for the map")
    if cams:
        try:
            cal = common.calib()
            ci = common.camera_index()
        except Exception as e:  # noqa: BLE001
            problems.append(f"cameras: {e}")
            cal, ci = {}, {}
        import cv2
        for c in cams:
            n = c["name"]
            if n not in cal:
                continue
            _, t, files = ci[n]
            flag = ("main " if c["main"] else "") + ("map" if c["use"] else "view only")
            size = f"{cal[n]['W']}x{cal[n]['H']}"
            line = f"  {n:14s} {flag:9s} {len(files):6d} frames  {size:9s}  weight {c['weight']}"
            if not files:
                problems.append(f"camera {n}: no frames in {rig['camera_index']} with camera = {c['index_name']!r}")
            else:
                im = cv2.imread(os.path.join(rec, files[len(files) // 2]))
                if im is None:
                    problems.append(f"camera {n}: cannot read {files[len(files) // 2]}")
                elif (im.shape[1], im.shape[0]) != (cal[n]["W"], cal[n]["H"]):
                    problems.append(f"camera {n}: images are {im.shape[1]}x{im.shape[0]}, calibration says {size}")
                if ros is not None and len(t) and (t[-1] < ros[0] - 1e9 or t[0] > ros[-1] + 1e9):
                    problems.append(f"camera {n}: its time stamps do not overlap the LiDAR's (same clock needed)")
            print(line)
        if any(c["use"] for c in cams) and not rig.get("review_only"):
            sys.path.insert(0, HERE)
            from s3b_camera_bev import find_yolop
            y = find_yolop()
            print(f"YOLOPv2    {y or 'NOT FOUND'}")
            if not y:
                problems.append("YOLOPv2 weights missing: download "
                                "https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt to "
                                f"{os.path.join(HERE, 'weights', 'yolopv2.pt')} (or pass --yolop)")
    else:
        print("  (none: the map is built from LiDAR alone, all lines are classified white)")
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        print(f"GPU        {gpu or 'none (the camera step runs on the CPU and is much slower)'}")
    except ImportError:
        problems.append("PyTorch is not installed (pip install -r requirements.txt)")
    for f in ("hdmap_auto.json", "hdmap_edit.json"):
        if os.path.exists(os.path.join(common.OUT, f)):
            print(f"found      {os.path.join(common.OUT, f)}")
    for w in warnings:
        print("WARNING:", w)
    for p in problems:
        print("PROBLEM:", p)
    if problems:
        return 1
    print("\nOK. Next:  python3 hdmap.py", "review" if rig.get("review_only") else "run", args.recording)
    return 0


# ------------------------------------------------------------------ run
def cmd_run(args):
    rec, common = setup(args)
    if args.list:
        for n, (name, _, what) in enumerate(STEPS, 1):
            print(f"{n:2d}  {name:11s} {what}")
        return 0
    try:
        if common.rig().get("review_only"):
            sys.exit("this recording is review-only (no LiDAR scans); open it with:  python3 hdmap.py review "
                     + args.recording)
    except common.RigError as e:
        sys.exit(str(e))
    steps = STEPS
    if args.only:
        steps = [s for s in STEPS if s[0] in args.only]
    else:
        a = NAMES.index(args.start) if args.start else 0
        b = NAMES.index(args.stop) + 1 if args.stop else len(STEPS)
        steps = STEPS[a:b]
    logs = os.path.join(common.OUT, "logs")
    os.makedirs(logs, exist_ok=True)
    t0 = time.time()
    for n, (name, cmd, what) in enumerate(steps, 1):
        t1 = time.time()
        print(f"[{n}/{len(steps)}] {name}: {what}", flush=True)
        a = [x.format(out=common.OUT) for x in cmd]
        if py(*a, log=os.path.join(logs, f"{name}.log")) != 0:
            print(f"\nstep '{name}' failed; log: {os.path.join(logs, name + '.log')}\n"
                  f"fix it, then continue with:  python3 hdmap.py run {args.recording} --from {name}")
            return 1
        print(f"      done in {time.time() - t1:.0f} s", flush=True)
    print(f"\nfinished in {(time.time() - t0) / 60:.1f} min. Review the map with:  "
          f"python3 hdmap.py review {args.recording}")
    return 0


# ------------------------------------------------------------------ review, refine, export
def cmd_review(args):
    rec, common = setup(args)
    if not os.path.exists(os.path.join(common.OUT, "hdmap_auto.json")):
        sys.exit(f"no map in {common.OUT} yet. Build it first:  python3 hdmap.py run {args.recording}")
    os.environ["PORT"] = str(args.port)
    url = f"http://127.0.0.1:{args.port}"
    print(f"review tool: {url}  (press ? in the page for the controls, Ctrl+C here to stop)")
    if not args.no_browser:
        import threading
        import urllib.request

        def open_when_ready():  # loading the map rasters takes a few seconds to a minute
            for _ in range(300):
                try:
                    urllib.request.urlopen(url + "/api/meta", timeout=1)
                    webbrowser.open(url)
                    return
                except OSError:
                    time.sleep(1)
        threading.Thread(target=open_when_ready, daemon=True).start()
    return subprocess.call([sys.executable, os.path.join(HERE, "tool", "server.py")], cwd=HERE)


def cmd_refine(args):
    rec, common = setup(args)
    return py("s9_refine.py", *(["--apply"] if args.apply else []))


def cmd_export(args):
    rec, common = setup(args)
    src = os.path.join(common.OUT, "hdmap_edit.json")
    if not os.path.exists(src):
        src = os.path.join(common.OUT, "hdmap_auto.json")
        print("no edited map yet: exporting the automatic map")
    for a in (["s7_qa.py", src], ["s6_export.py", src], ["s10_export_3d.py", src]):
        if py(*a) != 0:
            return 1
    if args.zip:
        if src.endswith("hdmap_auto.json"):
            sys.exit("--zip packages the edited map; save it in the review tool first")
        return py("s11_package.py")
    print(f"exports are in {os.path.join(common.OUT, 'export')}")
    return 0


DEMO_BRANCH = "demo-data"
DEMO_NAME = "demo_intersection"


def cmd_demo(args):
    """Fetch the demo (branch demo-data of this repository, stored with Git LFS), unzip it and review it."""
    import shutil
    import zipfile
    root = os.path.abspath(args.dir)
    rec = os.path.join(root, DEMO_NAME)
    if not os.path.exists(os.path.join(rec, "rig.json")):
        url = args.url
        if not url:
            r = subprocess.run(["git", "-C", HERE, "remote", "get-url", "origin"], capture_output=True, text=True)
            url = r.stdout.strip()
        if not url:
            sys.exit("cannot tell where this code was cloned from; pass --url <repository url>")
        tmp = os.path.join(root, ".download")
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(root, exist_ok=True)
        print(f"downloading the demo (about 80 MB) from branch {DEMO_BRANCH} of {url} ...")
        if subprocess.call(["git", "clone", "--depth", "1", "--branch", DEMO_BRANCH, "--single-branch", url, tmp]):
            sys.exit("download failed (see the git message above)")
        zp = os.path.join(tmp, DEMO_NAME + ".zip")
        if not zipfile.is_zipfile(zp):
            shutil.rmtree(tmp, ignore_errors=True)
            sys.exit("the demo is stored with Git LFS: install it (sudo apt install git-lfs; git lfs install) "
                     "and run this command again")
        with zipfile.ZipFile(zp) as z:
            z.extractall(root)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"demo unpacked to {rec}")
    args.recording = rec
    args.out = None
    return cmd_review(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    def add(name, help_, fn):
        p = sub.add_parser(name, help=help_, description=help_)
        p.add_argument("recording", help="recording folder")
        p.add_argument("--out", help="output folder (default <recording>/hdmap_output)")
        p.set_defaults(fn=fn)
        return p

    p = sub.add_parser("demo", help="download a small example and open it in the review tool",
                       description=cmd_demo.__doc__)
    p.add_argument("--dir", default=os.path.join(HERE, "demo"), help="where to put the demo (default demo/)")
    p.add_argument("--url", help="repository to download from (default: where this code was cloned from)")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.set_defaults(fn=cmd_demo)
    p = add("init", "write rig.json for a recording, then check it", cmd_init)
    p.add_argument("--force", action="store_true", help="replace an existing rig.json")
    p.add_argument("--yolop", help="path of yolopv2.pt")
    p = add("check", "check the recording, the rig and the tools", cmd_check)
    p.add_argument("--yolop", help="path of yolopv2.pt")
    p = add("run", "build the automatic map", cmd_run)
    p.add_argument("--from", dest="start", choices=NAMES, metavar="STEP", help="start at this step")
    p.add_argument("--to", dest="stop", choices=NAMES, metavar="STEP", help="stop after this step")
    p.add_argument("--only", nargs="+", choices=NAMES, metavar="STEP", help="run only these steps")
    p.add_argument("--list", action="store_true", help="list the steps and exit")
    p.add_argument("--yolop", help="path of yolopv2.pt")
    p = add("review", "open the review tool", cmd_review)
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8765)))
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p = add("refine", "carry your edits into lanes, turn lanes and intersections (-> hdmap_refined.json)",
            cmd_refine)
    p.add_argument("--apply", action="store_true", help="update hdmap_edit.json itself (old copy kept in history/)")
    p = add("export", "write the Argoverse 2 and 3D exports of the edited map", cmd_export)
    p.add_argument("--zip", action="store_true", help="also package everything in one zip")
    args = ap.parse_args()
    sys.exit(args.fn(args) or 0)


if __name__ == "__main__":
    main()
