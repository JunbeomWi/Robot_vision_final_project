import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from pose_core import PoseEstimator, load_calibration, rotation_angle_deg

HERE = Path(__file__).parent
W, H = 1280, 720
K_TRUE = np.array([[950.0, 0, 652.0], [0, 950.0, 355.0], [0, 0, 1]])
DIST0 = np.zeros(5)

parser = argparse.ArgumentParser()
parser.add_argument("--noise", type=float, default=2.0)
parser.add_argument("--blur", type=int, default=3)
parser.add_argument("--save", action="store_true", help="save rendered pose scenes as PNG")
args = parser.parse_args()
rng = np.random.default_rng(0)


def make_T(R=np.eye(3), t=(0, 0, 0)):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def rot_z(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def look_at(cam_pos, target, up=(0, 0, 1)):
    z = np.asarray(target, float) - cam_pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_world_cam = np.column_stack([x, y, z])
    return np.linalg.inv(make_T(R_world_cam, cam_pos))


def tag_image(tag_id, side_px=400):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    tag = cv2.aruco.generateImageMarker(d, tag_id, side_px)
    margin = side_px // 8
    return cv2.copyMakeBorder(tag, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255), margin


def warp_onto(canvas, src, T_cam_plane, m_per_px, origin_px, K):
    ox, oy = origin_px
    A = np.array([[m_per_px, 0, -ox * m_per_px], [0, -m_per_px, oy * m_per_px], [0, 0, 1]])
    Hm = K @ np.column_stack([T_cam_plane[:3, 0], T_cam_plane[:3, 1], T_cam_plane[:3, 3]]) @ A
    warped = cv2.warpPerspective(src, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(src, 255), Hm, (W, H)) > 127
    canvas[mask] = warped[mask]


def finish(canvas):
    if args.blur > 1:
        canvas = cv2.GaussianBlur(canvas, (args.blur, args.blur), 0)
    return np.clip(canvas + rng.normal(0, args.noise, canvas.shape), 0, 255).astype(np.uint8)


def calibration_test():
    cols, rows, square = 9, 6, 0.025
    sq_px = 60
    board = np.zeros(((rows + 1) * sq_px, (cols + 1) * sq_px), np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2:
                board[r * sq_px:(r + 1) * sq_px, c * sq_px:(c + 1) * sq_px] = 255
    board = cv2.copyMakeBorder(board, sq_px, sq_px, sq_px, sq_px, cv2.BORDER_CONSTANT, value=255)
    m_per_px = square / sq_px
    center = (board.shape[1] / 2, board.shape[0] / 2)

    tmp = Path(tempfile.mkdtemp())
    (tmp / "imgs").mkdir()
    n = 0
    for i in range(40):
        if n == 20:
            break
        R = cv2.Rodrigues(rng.uniform(-0.7, 0.7, 3) * np.array([1, 1, 0.3]))[0]
        R = R @ np.diag([1, -1, -1])
        z = rng.uniform(0.4, 0.8)
        t = np.array([rng.uniform(-0.25, 0.25) * z, rng.uniform(-0.15, 0.15) * z, z])
        canvas = np.full((H, W), 160, np.uint8)
        warp_onto(canvas, board, make_T(R, t), m_per_px, center, K_TRUE)
        img = finish(canvas)
        if cv2.findChessboardCorners(img, (cols, rows), flags=cv2.CALIB_CB_FAST_CHECK)[0]:
            cv2.imwrite(str(tmp / "imgs" / f"calib_{n:02d}.png"), img)
            n += 1
    out = tmp / "calibration.yaml"
    r = subprocess.run([sys.executable, str(HERE / "camera_calibration.py"), "--square", str(square),
                        "--images", str(tmp / "imgs"), "--out", str(out)], capture_output=True, text=True)
    rms_line = [l for l in r.stdout.splitlines() if l.startswith("RMS")]
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise SystemExit("camera_calibration.py failed")
    K, _, size = load_calibration(out)
    est = [K[0, 0], K[1, 1], K[0, 2], K[1, 2]]
    true = [K_TRUE[0, 0], K_TRUE[1, 1], K_TRUE[0, 2], K_TRUE[1, 2]]
    print(f"[1] Calibration from {n} synthetic photos: {rms_line[0] if rms_line else ''}")
    for name, e, t in zip(["fx", "fy", "cx", "cy"], est, true):
        print(f"    {name}: est {e:7.1f}  true {t:7.1f}  err {e - t:+5.1f} px")
    ok = all(abs(e - t) < 10 for e, t in zip(est, true)) and size == (W, H)
    print("    ->", "PASS" if ok else "FAIL")
    return ok


def pose_test(cam_pos, label, strict=True):
    tag0, m0 = tag_image(0)
    tag1, m1 = tag_image(1)
    s0, s1 = 0.122, 0.084
    box_h = 0.144
    T_cam_world = look_at(np.array(cam_pos), np.array([0.0, 0.25, 0.05]))
    est = PoseEstimator(K_TRUE, DIST0)

    base = np.array([0.0, 0.40, box_h])
    cases = [("base", base, 0), ("x +5cm", base + [0.05, 0, 0], 0), ("x -5cm", base + [-0.05, 0, 0], 0),
             ("y +5cm", base + [0, 0.05, 0], 0), ("yaw 15", base, 15), ("yaw 30", base, 30),
             ("yaw 45", base, 45)]
    print(f"\n[2] {label}: camera at {cam_pos} m. Object tag pose in world frame "
          f"(raw, no filter). noise={args.noise} blur={args.blur}")
    print(f"    {'case':8}{'x':>8}{'y':>8}{'z':>8}   {'pos err':>8}  {'rot err':>8}  {'yaw est':>8}")
    worst_pos, worst_rot = 0.0, 0.0
    for i, (name, pos, yaw) in enumerate(cases):
        T_world_obj = make_T(rot_z(yaw), pos)
        canvas = np.full((H, W), 190, np.uint8)
        warp_onto(canvas, tag0, T_cam_world, s0 / (tag0.shape[0] - 2 * m0),
                  (tag0.shape[1] / 2, tag0.shape[0] / 2), K_TRUE)
        warp_onto(canvas, tag1, T_cam_world @ T_world_obj, s1 / (tag1.shape[0] - 2 * m1),
                  (tag1.shape[1] / 2, tag1.shape[0] / 2), K_TRUE)
        img = finish(canvas)
        if args.save:
            cv2.imwrite(str(HERE / f"synthetic_{label.split()[0]}_{name.replace(' ', '_')}.png"), img)
        res = est.process(img, 10.0 * i)
        if not res.valid:
            print(f"    {name:8}  NOT DETECTED (ref={res.ref_visible}, obj={res.obj_visible})")
            worst_pos = float("inf")
            continue
        p = res.position
        pos_err = np.linalg.norm(p - pos) * 1000
        rot_err = rotation_angle_deg(res.T_world_obj[:3, :3], T_world_obj[:3, :3])
        worst_pos, worst_rot = max(worst_pos, pos_err), max(worst_rot, rot_err)
        print(f"    {name:8}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}   {pos_err:6.1f}mm  {rot_err:6.2f}deg"
              f"  {res.rpy_deg[2]:7.1f}")
    print(f"    ambiguous (flip) frames resolved by prior: {est.ambiguous_frames}")
    ok = worst_pos < 15 and worst_rot < 3
    if strict:
        print(f"    worst: {worst_pos:.1f} mm, {worst_rot:.2f} deg ->", "PASS" if ok else "FAIL")
    else:
        print(f"    worst: {worst_pos:.1f} mm, {worst_rot:.2f} deg (info only: small tag seen almost "
              "edge-on, depth error grows; place the camera higher/closer)")
        ok = worst_rot < 3

    from pose_core import rotmat_to_quat
    q = rotmat_to_quat(rot_z(30))
    q_ok = np.allclose(q, [0, 0, np.sin(np.radians(15)), np.cos(np.radians(15))])
    print(f"    quaternion check (yaw 30 deg) = {np.round(q, 4)} ->", "PASS" if q_ok else "FAIL")
    return ok and q_ok


if __name__ == "__main__":
    results = [calibration_test(),
               pose_test([0.0, -0.45, 0.55], "typical view (like the team photos)"),
               pose_test([0.0, -0.75, 0.40], "grazing view (low camera, far box)", strict=False)]
    print("\nALL PASS" if all(results) else "\nSOME TESTS FAILED")
    sys.exit(0 if all(results) else 1)
