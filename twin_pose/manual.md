# User manual

## Setup
  pip install opencv-python numpy
  Run everything from the twin_pose folder.
  python verification.py  -> should print ALL PASS

## Source code tree

### capture_images.py
* saves checkerboard images for camera calibration 
* file directory : ../calib_images

### camera_calibration.py
* calibrates the camera from the saved images

### pose_estimation.py
* AprilTag pose estimation (main program)

### pose_core.py
* shared functions (not run directly)

### verification.py
* quick check that the code works (no camera needed)


## Execution

### 1. python capture_images.py --camera 0
* Take about 20 photos
    * 5 : center and four corners, facing the camera
    * 4 : top edge toward the camera x2, bottom edge toward the camera x2 (about 30 deg)
    * 4 : left edge toward the camera x2, right edge toward the camera x2 (about 30 deg)
    * 4 : tilted, near the corners
    * 3 : closer and farther

* Hold still for a moment before pressing SPACE (blur adds error).
* A tilted board should look like a trapezoid.
* Press q to quit (keyboard in English mode).

### 2. python camera_calibration.py --square 0.025
* RMS around 0.5 px is good, must be below 1.0
* If it works, it prints "Saved" and creates twin_pose/calibration.yaml (camera matrix K, distortion, image size). Step 3 needs this file.
* If RMS is 1.0 or higher, calibration.yaml is NOT created.
* Retake the photos and run step 2 again.
* 0.025 means side of one checkerboard square, in meters

### 3. python pose_estimation.py --camera 0 --tag-sizes 0:0.122,1:0.084
* Needs calibration.yaml from step 2. ("calibration.yaml not found" means step 2 did not finish.)
* Tag 0 (on the floor) = world frame, tag 1 (on the box) = object
* Shows the position and rotation of tag 1 relative to tag 0
* 0.122 means black square side of tag 0, 0.084 means black square side of tag 1, in meters

### What the numbers mean
All sizes are in meters (mm / 1000). Measure them on your own printout.

* square 0.025  (checkerboard)
    - Side of ONE square.
    - Measure 9 squares in a row and divide by 9 (more accurate than one square).
      e.g. 9 squares = 234 mm -> 26 mm -> 0.026
    - Barely changes the calibration result. It is mainly saved as a record.

* tag-sizes 0:0.122,1:0.084  (AprilTags)
    - Format is id:size, separated by commas.
    - Size = outer edge of the black border, edge to edge. Do NOT include the white margin.
    - Printed at 100% scale, tag 0 should be 122 mm and tag 1 should be 84 mm.
    - This one must be accurate. If the size is off by 1%, the distance and position are also off by about 1%.

### Notes
  - Check that the window shows the right camera. A black screen usually means the wrong camera number.
  - Calibration is per camera. If you use a different camera, redo steps 1 and 2.
  - When retaking photos, use a new folder so old and new photos don't mix:
    * python capture_images.py --camera 0 --out calib_images2
    * python camera_calibration.py --square 0.025 --images calib_images2
  - Print the tags at 100% scale (turn off "fit to page") and keep them flat.
  - Yellow number next to a tag = distance from the camera to that tag. 
    * x, y, z only show up when both tags are visible.