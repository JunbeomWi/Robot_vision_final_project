import argparse
import csv
import json
import socket
import time
from pathlib import Path

import cv2

from pose_core import (DEFAULT_OBJ_ID, DEFAULT_REF_ID, PoseEstimator, load_calibration,
                       open_camera, parse_tag_sizes)

HERE = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--calib", default=str(HERE / "calibration.yaml"))
parser.add_argument("--tag-sizes", default="0:0.122,1:0.084", help="id:side_m,... (black border side)")
parser.add_argument("--ref-id", type=int, default=DEFAULT_REF_ID)
parser.add_argument("--obj-id", type=int, default=DEFAULT_OBJ_ID)
parser.add_argument("--obj-offset", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                    metavar=("X", "Y", "Z"),
                    help="offset from tag center to published point, in the tag frame (m). "
                         "Box center for a tag on the box top: 0 0 -0.072")
parser.add_argument("--hold-ref", action="store_true",
                    help="reuse the last reference pose if tag 0 is briefly hidden (fixed camera only)")
parser.add_argument("--log", help="CSV file to log every frame")
parser.add_argument("--udp", help="HOST:PORT to send each valid pose as JSON (for ros2/object_pose_node.py)")
parser.add_argument("--camera-delay-ms", type=float, default=0.0,
                    help="measured camera delay, subtracted from the timestamp")
parser.add_argument("--no-display", action="store_true")
args = parser.parse_args()

tag_sizes = parse_tag_sizes(args.tag_sizes)
missing = [i for i in (args.ref_id, args.obj_id) if i not in tag_sizes]
if missing:
    raise SystemExit(f"--tag-sizes has no size for tag {missing}. Example: 0:0.122,1:0.084")

## Calibration and Camera
K, dist, calib_size = load_calibration(args.calib)
cap, size = open_camera(args.camera, *calib_size)
if size != calib_size:
    raise SystemExit(f"Camera gives {size} but calibration is for {calib_size}. "
                     "Calibrate again at this resolution.")

## Pose estimator
est = PoseEstimator(K, dist, tag_sizes, args.ref_id, args.obj_id,
                    args.obj_offset, args.hold_ref)

## Save log data
writer = None
if args.log:
    log_path = Path(args.log)
    n = 1
    while log_path.exists():
        log_path = Path(args.log).with_stem(f"{Path(args.log).stem}_{n}")
        n += 1
    log_file = open(log_path, "x", newline="")
    print(f"Logging to {log_path}")
    writer = csv.writer(log_file)
    writer.writerow(["stamp", "frame", "marker", "ref_visible", "obj_visible", "valid",
                     "x", "y", "z", "qx", "qy", "qz", "qw", "roll_deg", "pitch_deg", "yaw_deg",
                     "ref_reproj_px", "obj_reproj_px", "proc_ms", "total_ms"])

sock, udp_addr = None, None
if args.udp:
    host, port = args.udp.rsplit(":", 1)
    try:
        udp_addr = (socket.gethostbyname(host), int(port))
    except OSError:
        raise SystemExit(f"--udp: cannot resolve host '{host}'.")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    print(f"Sending poses to udp://{host}:{port}")

## Pose calculation
udp_failing = False
frame_idx, marker, fps, last = 0, 0, 0.0, time.time()
try:
    while True:
        ok = cap.grab()
        stamp = time.time() - args.camera_delay_ms / 1000
        if ok:
            ok, frame = cap.retrieve()
        if not ok:
            break
        proc_start = time.perf_counter()
        res = est.process(frame, stamp)
        proc_ms = (time.perf_counter() - proc_start) * 1000

        if res.valid and sock:
            msg = {"stamp": stamp, "age": max(time.time() - stamp, 0.0), "frame": frame_idx,
                   "position": [float(v) for v in res.position],
                   "orientation": [float(v) for v in res.quaternion],   # x, y, z, w
                   "ref_visible": res.ref_visible}
            try:
                sock.sendto(json.dumps(msg).encode(), udp_addr)
                if udp_failing:
                    print("UDP send recovered.")
                udp_failing = False
            except OSError as e:
                if not udp_failing:
                    print(f"WARNING: UDP send failed ({e}). Continuing.")
                udp_failing = True
        total_ms = (time.time() - stamp) * 1000

        if writer:
            pose = ([*res.position, *res.quaternion, *res.rpy_deg] if res.valid else [""] * 10)
            reproj = [f"{res.tags[i][2]:.3f}" if i in res.tags else "" for i in (args.ref_id, args.obj_id)]
            writer.writerow([f"{stamp:.4f}", frame_idx, marker, int(res.ref_visible), int(res.obj_visible),
                             int(res.valid), *[f"{v:.5f}" if v != "" else "" for v in pose],
                             *reproj, f"{proc_ms:.1f}", f"{total_ms:.1f}"])

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
        last = now
        if not args.no_display:
            est.draw(frame, res)
            cv2.putText(frame, f"{fps:4.1f} FPS  marker={marker}  m: marker  q: quit",
                        (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            cv2.imshow("twin_pose", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("m"):
                marker += 1
                print(f"marker -> {marker}")
        elif frame_idx % 30 == 0 and res.valid:
            print("xyz [m] =", " ".join(f"{v:+.3f}" for v in res.position))
        frame_idx += 1
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()
    if writer:
        log_file.close()
        print(f"Saved {log_path}")
