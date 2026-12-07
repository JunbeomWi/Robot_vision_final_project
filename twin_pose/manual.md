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

## Filtering, logging and evaluation (Aryan)

### pose_filter.py
* position filters: EMA (moving average), One-Euro, none (shared by the ROS node and the evaluation)

### ros2/pose_logger_node.py
* subscribes to /object_pose, filters the position, publishes /object_pose_filtered (use this one for the twin in RViz)
* logs every pose to CSV: Timestamp, Raw_X/Y/Z, Filtered_X/Y/Z, QX/QY/QZ/QW, Tracking_Status (same format as final_experiment_data)

### 4. Run the logger (ROS 2 sourced, while object_pose_node.py publishes /object_pose)
  python3 ros2/pose_logger_node.py --ros-args -p log_file:=../logs/01_stationary.csv
* Default = the settings of our experiments: EMA alpha 0.3, about 10 Hz, "Lost" row after 2 s without a pose.
* Without log_file, the log goes to logs/log_<date>_<time>.csv. An existing file is never overwritten (_1, _2 is added).
* Ctrl+C stops it; every row is already saved.
* Useful parameters (-p name:=value):
    - filter:=one_euro  (beta:=30.0, min_cutoff_hz:=0.1)  less lag at the same smoothness
    - reset_on_reacquire:=true  restart the filter when the tag comes back
    - reacquire_skip:=1  ignore the first (often wrong) pose after the tag comes back
    - rate_hz:=0.0  log every pose instead of 10 Hz
    - alpha:=0.3, lost_timeout_s:=2.0, input_topic, output_topic

### 5. Evaluate (from the project folder)
  python3 evaluation/analyze.py
* Reads final_experiment_data/ (01_stationary ... 05_response_delay + ground_truth.csv)
* Writes evaluation/results/: results.md (tables), metrics.json, fig1-fig6 (png)
* Other data folder: python3 evaluation/analyze.py --data <folder> --out <folder>
