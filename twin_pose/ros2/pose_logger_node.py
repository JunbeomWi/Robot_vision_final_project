#!/usr/bin/env python3
"""Filter the object pose for the digital twin and log raw + filtered poses to CSV.

  /object_pose (PoseStamped, raw, from object_pose_node.py)
      -> position filter (pose_filter.py) -> /object_pose_filtered (PoseStamped, for RViz)
      -> CSV log: Timestamp, Raw_X/Y/Z, Filtered_X/Y/Z, QX/QY/QZ/QW, Tracking_Status

The CSV format is the one in final_experiment_data/, so evaluation/analyze.py reads it directly.
  * Timestamp is the time the sample was processed here (time.time(), seconds).
  * Orientation is not filtered; QX..QW are the raw quaternion (x, y, z, w).
  * If no pose arrives for lost_timeout_s, one "Lost" row is written: raw columns empty, filtered
    position and quaternion held at their last values. Logging resumes with the next pose.

The defaults reproduce the logged experiments (EMA alpha 0.3, ~10 Hz, no reset). Improvements found
in the evaluation are parameters: filter:=one_euro, reset_on_reacquire:=true, reacquire_skip:=1.

Run (ROS 2 sourced, from the twin_pose folder, while object_pose_node.py publishes /object_pose):
  python3 ros2/pose_logger_node.py
  python3 ros2/pose_logger_node.py --ros-args -p filter:=one_euro -p log_file:=../logs/06_new.csv
"""
import csv
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from pose_filter import make_filter  # noqa: E402

COLUMNS = ["Timestamp", "Raw_X", "Raw_Y", "Raw_Z", "Filtered_X", "Filtered_Y", "Filtered_Z",
           "QX", "QY", "QZ", "QW", "Tracking_Status"]
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PoseLoggerNode(Node):
    def __init__(self):
        super().__init__("pose_logger_node")
        self.declare_parameter("input_topic", "/object_pose")
        self.declare_parameter("output_topic", "/object_pose_filtered")
        self.declare_parameter("filter", "ema")              # ema | one_euro | none
        self.declare_parameter("alpha", 0.3)                 # ema
        self.declare_parameter("min_cutoff_hz", 0.1)         # one_euro
        self.declare_parameter("beta", 30.0)                 # one_euro
        self.declare_parameter("d_cutoff_hz", 1.0)           # one_euro
        self.declare_parameter("rate_hz", 10.0)              # process the latest pose at this rate; 0 = every pose
        self.declare_parameter("lost_timeout_s", 2.0)        # no pose for this long -> one "Lost" row
        self.declare_parameter("reacquire_gap_s", 0.5)       # a gap longer than this counts as a reacquisition
        self.declare_parameter("reset_on_reacquire", False)  # restart the filter after a reacquisition
        self.declare_parameter("reacquire_skip", 0)          # ignore the first N samples after a reacquisition
        self.declare_parameter("log", True)
        self.declare_parameter("log_file", "")               # empty -> <project>/logs/log_YYYYmmdd_HHMMSS.csv

        p = lambda name: self.get_parameter(name).value
        self.lost_timeout_s = float(p("lost_timeout_s"))
        self.reacquire_gap_s = float(p("reacquire_gap_s"))
        self.reacquire_skip = int(p("reacquire_skip"))
        if self.lost_timeout_s <= 0 or self.reacquire_gap_s <= 0 or self.reacquire_skip < 0:
            raise ValueError("lost_timeout_s and reacquire_gap_s must be > 0, reacquire_skip >= 0")
        self.filter = make_filter(
            p("filter"), alpha=float(p("alpha")), min_cutoff_hz=float(p("min_cutoff_hz")),
            beta=float(p("beta")), d_cutoff_hz=float(p("d_cutoff_hz")),
            reset_gap_s=self.reacquire_gap_s if p("reset_on_reacquire") else None)

        self.latest = None           # newest unprocessed PoseStamped
        self.last_quat = None
        self.last_valid_t = None     # processing time of the last valid pose
        self.lost_flagged = False
        self.skip_left = 0
        self.rows = 0

        self.writer, self.log_fh, self.log_path = None, None, None
        if p("log"):
            self._open_log(p("log_file"))

        self.pub = self.create_publisher(PoseStamped, p("output_topic"), 10)
        self.create_subscription(PoseStamped, p("input_topic"), self.on_pose, 10)
        rate = float(p("rate_hz"))
        self.every_pose = rate <= 0
        if not self.every_pose:
            self.create_timer(1.0 / rate, self.on_tick)
        self.create_timer(0.05, self.check_lost)
        self.get_logger().info(
            f"{p('input_topic')} -> {p('filter')} filter -> {p('output_topic')}"
            f" ({'every pose' if self.every_pose else f'{rate:g} Hz'})"
            + (f", logging to {self.log_path}" if self.log_path else ", not logging"))

    # ---------------------------------------------------------------- input
    def on_pose(self, msg):
        if self.every_pose:
            self.process(msg)
        else:
            self.latest = msg

    def on_tick(self):
        if self.latest is not None:
            msg, self.latest = self.latest, None
            self.process(msg)

    def process(self, msg):
        t = time.time()
        pos = msg.pose.position
        q = msg.pose.orientation
        raw = np.array([pos.x, pos.y, pos.z], dtype=float)
        quat = [q.x, q.y, q.z, q.w]
        if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(quat)):
            self.get_logger().warn("ignoring a pose with non-finite values")
            return

        if self.last_valid_t is not None and t - self.last_valid_t > self.reacquire_gap_s:
            self.skip_left = self.reacquire_skip      # the first samples after a gap are often bad
        if self.skip_left > 0 and self.filter.hold() is not None:
            self.skip_left -= 1
            filtered = self.filter.hold()             # log the raw sample, keep the twin where it was
        else:
            filtered = self.filter.update(t, raw)

        self.last_valid_t, self.last_quat, self.lost_flagged = t, quat, False
        self.publish(msg, filtered, quat)
        self.log([t, *raw, *filtered, *quat, "Detected"])

    def check_lost(self):
        if self.last_valid_t is None or self.lost_flagged:
            return
        now = time.time()
        if now - self.last_valid_t > self.lost_timeout_s:
            self.lost_flagged = True
            self.get_logger().warn(f"object pose lost (nothing for {self.lost_timeout_s:g} s)")
            self.log([now, "", "", "", *self.filter.hold(), *self.last_quat, "Lost"])

    # ---------------------------------------------------------------- output
    def publish(self, src, filtered, quat):
        out = PoseStamped()
        out.header = src.header                       # keep the camera timestamp and frame
        out.pose.position.x, out.pose.position.y, out.pose.position.z = map(float, filtered)
        (out.pose.orientation.x, out.pose.orientation.y,
         out.pose.orientation.z, out.pose.orientation.w) = map(float, quat)
        self.pub.publish(out)

    def _open_log(self, log_file):
        if log_file:
            path = Path(log_file).expanduser()
        else:
            path = PROJECT_ROOT / "logs" / time.strftime("log_%Y%m%d_%H%M%S.csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        stem, n = path, 1
        while path.exists():                          # never overwrite an earlier experiment
            path = stem.with_name(f"{stem.stem}_{n}{stem.suffix}")
            n += 1
        self.log_path = path
        self.log_fh = open(path, "x", newline="")
        self.writer = csv.writer(self.log_fh)
        self.writer.writerow(COLUMNS)

    def log(self, row):
        if self.writer is None:
            return
        self.writer.writerow([repr(float(v)) if not isinstance(v, str) else v for v in row])
        self.log_fh.flush()                           # keep the data if the node is killed
        self.rows += 1

    def close(self):
        if self.log_fh:
            self.log_fh.close()
            self.get_logger().info(f"saved {self.rows} rows to {self.log_path}")


def _stop(signum, frame):
    raise KeyboardInterrupt


def main():
    # Handle Ctrl+C (SIGINT) and kill (SIGTERM) here, not in rclpy, so the log is closed before
    # ROS shuts down. Installing the handlers also covers shells that start the node with SIGINT ignored.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    node = PoseLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
