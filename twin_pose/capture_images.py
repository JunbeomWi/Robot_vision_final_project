import argparse
from pathlib import Path

import cv2

from pose_core import open_camera

HERE = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--cols", type=int, default=9, help="inner corners per row")
parser.add_argument("--rows", type=int, default=6, help="inner corners per column")
parser.add_argument("--out", default=str(HERE / "calib_images"))
args = parser.parse_args()

## Ready to save images
pattern = (args.cols, args.rows)
out_dir = Path(args.out)
out_dir.mkdir(exist_ok=True)
count = len(list(out_dir.glob("*.png")))

## Open camera
cap, (w, h) = open_camera(args.camera, args.width, args.height)
print(f"Camera {args.camera}: {w}x{h}. Saving to {out_dir}")

## AprilTag detection
while True:
    ok, frame = cap.read()
    if not ok:
        break
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)  # Change to gray
    found, corners = cv2.findChessboardCorners(gray, pattern, flags=cv2.CALIB_CB_FAST_CHECK)    # Find corner

    display = frame.copy()
    if found:
        cv2.drawChessboardCorners(display, pattern, corners, found)
    status = "FOUND - SPACE to save" if found else "board not found"
    cv2.putText(display, f"{status}   saved: {count}   q: quit", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if found else (0, 0, 255), 2)
    cv2.imshow("capture calibration images", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" ") and found:
        path = out_dir / f"calib_{count:02d}.png"
        cv2.imwrite(str(path), frame)          # save the clean frame, not the drawing
        count += 1
        print(f"saved {path}")

## Close
cap.release()
cv2.destroyAllWindows()
print(f"\n{count} images. With 15 or more, run camera_calibration.py.")
