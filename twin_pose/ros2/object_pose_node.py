#!/usr/bin/env python3
import json
import math
import os
import socket
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.time import Time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


class ObjectPoseNode(Node):
    def __init__(self):
        super().__init__("object_pose_node")
        self.declare_parameter("source", "udp")
        self.declare_parameter("topic", "/object_pose")
        self.declare_parameter("frame_id", "world")
        self.declare_parameter("udp_port", 5005)
        self.declare_parameter("calib", os.path.join(os.path.dirname(__file__), "..", "calibration.yaml"))
        self.declare_parameter("camera", 0)
        self.declare_parameter("tag_sizes", "0:0.122,1:0.084")
        self.declare_parameter("ref_id", 0)
        self.declare_parameter("obj_id", 1)
        self.declare_parameter("obj_offset", [0.0, 0.0, 0.0])
        self.declare_parameter("hold_ref", False)

        p = lambda name: self.get_parameter(name).value
        self.frame_id = p("frame_id")
        self.pub = self.create_publisher(PoseStamped, p("topic"), 10)
        self.count = 0

        if p("source") == "udp":
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(("0.0.0.0", int(p("udp_port"))))
            self.sock.setblocking(False)
            self.create_timer(0.002, self.poll_udp)
            self.get_logger().info(f"Listening on udp://0.0.0.0:{p('udp_port')} -> {p('topic')}")
        else:
            from pose_core import PoseEstimator, load_calibration, open_camera, parse_tag_sizes
            K, dist, size = load_calibration(p("calib"))
            self.cap, got = open_camera(int(p("camera")), *size)
            if got != size:
                raise SystemExit(f"Camera gives {got}, calibration is for {size}.")
            self.est = PoseEstimator(K, dist, parse_tag_sizes(p("tag_sizes")), int(p("ref_id")),
                                     int(p("obj_id")), list(p("obj_offset")), bool(p("hold_ref")))
            self.create_timer(0.001, self.grab_frame)
            self.get_logger().info(f"Camera {p('camera')} {size[0]}x{size[1]} -> {p('topic')}")

        self.create_timer(5.0, self.report)

    def publish(self, position, quat_xyzw, stamp_sec=None):
        msg = PoseStamped()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = (Time(nanoseconds=int(stamp_sec * 1e9)).to_msg() if stamp_sec
                            else self.get_clock().now().to_msg())
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = map(float, position)
        (msg.pose.orientation.x, msg.pose.orientation.y,
         msg.pose.orientation.z, msg.pose.orientation.w) = map(float, quat_xyzw)
        self.pub.publish(msg)
        self.count += 1

    def parse_packet(self, data):
        m = json.loads(data)
        position = [float(v) for v in m["position"]]
        orientation = [float(v) for v in m["orientation"]]
        age = float(m["age"])
        if len(position) != 3 or len(orientation) != 4:
            raise ValueError("position needs 3 values and orientation needs 4")
        if not all(math.isfinite(v) for v in [*position, *orientation, age]) or age < 0:
            raise ValueError("values must be finite and age must not be negative")
        return position, orientation, age

    def poll_udp(self):
        latest = None
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            try:
                latest = self.parse_packet(data)
            except (ValueError, KeyError, TypeError, OverflowError) as e:
                self.get_logger().warn(f"bad packet: {e!r}")
        if latest is not None:
            position, orientation, age = latest
            now = self.get_clock().now().nanoseconds / 1e9
            self.publish(position, orientation, max(now - age, 0.0))

    def grab_frame(self):
        ok, frame = self.cap.read()
        stamp = time.time()
        if not ok:
            return
        res = self.est.process(frame, stamp)
        if res.valid:
            self.publish(res.position, res.quaternion, stamp)

    def report(self):
        self.get_logger().info(f"published {self.count} poses in the last 5 s")
        self.count = 0


def main():
    rclpy.init()
    node = ObjectPoseNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
