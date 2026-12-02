import argparse
from pathlib import Path

import cv2
import numpy as np

from pose_core import save_calibration

HERE = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--square", type=float, required=True, help="square side in meters")
parser.add_argument("--cols", type=int, default=9)
parser.add_argument("--rows", type=int, default=6)
parser.add_argument("--images", default=str(HERE / "calib_images"))
parser.add_argument("--out", default=str(HERE / "calibration.yaml"))
parser.add_argument("--drop-worst", type=int, default=0,
                    help="remove the N images with the highest error and recalibrate")
args = parser.parse_args()

## Checkerboard coordinate
pattern = (args.cols, args.rows)
board = np.zeros((args.cols * args.rows, 3), np.float32)
board[:, :2] = np.mgrid[0:args.cols, 0:args.rows].T.reshape(-1, 2) * args.square

## Find images 
names, obj_pts, img_pts, image_size = [], [], [], None
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
paths = sorted(Path(args.images).glob("*.png")) + sorted(Path(args.images).glob("*.jpg"))
if not paths:
    raise SystemExit(f"No images in {args.images}. Run capture_images.py first.")

for path in paths:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    size = gray.shape[::-1]
    if image_size is None:
        image_size = size
    elif size != image_size:
        raise SystemExit(f"{path.name} is {size}, others are {image_size}. Use one resolution only.")
    found, corners = cv2.findChessboardCorners(gray, pattern)
    if not found:
        print(f"  skipped (board not found): {path.name}")
        continue
    grid = corners.reshape(args.rows, args.cols, 2)
    spacing = min(np.linalg.norm(np.diff(grid, axis=0), axis=2).min(),
                  np.linalg.norm(np.diff(grid, axis=1), axis=2).min())
    half = int(np.clip(spacing / 2, 2, 11))
    corners = cv2.cornerSubPix(gray, corners, (half, half), (-1, -1), criteria)
    names.append(path.name)
    obj_pts.append(board)
    img_pts.append(corners)


## Calibration
def calibrate(obj_pts, img_pts):
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(obj_pts, img_pts, image_size, None, None)  # No inital value
    errs = []
    for objp, imgp, rvec, tvec in zip(obj_pts, img_pts, rvecs, tvecs):
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        errs.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2, axis=1)))))
    return rms, K, dist, errs

print(f"Using {len(names)} / {len(paths)} images, resolution {image_size[0]}x{image_size[1]}")
if not names:
    raise SystemExit(f"The {args.cols}x{args.rows} board was not found in any image. Check --cols/--rows or retake the photos.")
if len(names) < 10:
    print("  WARNING: fewer than 10 usable images; the result may be unstable.")
rms, K, dist, errs = calibrate(obj_pts, img_pts)

if args.drop_worst > 0 and len(names) - args.drop_worst >= 10:
    worst = set(np.argsort(errs)[-args.drop_worst:])
    print("Dropping:", ", ".join(names[i] for i in sorted(worst)))
    keep = [i for i in range(len(names)) if i not in worst]
    names = [names[i] for i in keep]
    obj_pts = [obj_pts[i] for i in keep]
    img_pts = [img_pts[i] for i in keep]
    rms, K, dist, errs = calibrate(obj_pts, img_pts)

print("\nPer-image reprojection error (px):")
for name, e in zip(names, errs):
    print(f"  {name}: {e:.3f}" + ("   <- high, consider deleting" if e > 1.0 else ""))

print(f"\nRMS reprojection error: {rms:.3f} px  ({'good' if rms < 0.5 else 'ok' if rms < 1.0 else 'TOO HIGH'})")
print(f"fx={K[0, 0]:.1f}  fy={K[1, 1]:.1f}  cx={K[0, 2]:.1f}  cy={K[1, 2]:.1f}")
print("dist =", np.array2string(dist.ravel(), precision=4))

if not rms < 1.0:
    raise SystemExit(f"\nNot saved: RMS {rms:.3f} px is too high (must be below 1.0). {args.out} was not changed.")

save_calibration(args.out, K, dist, image_size, rms, args.square)
print(f"\nSaved {args.out}")
