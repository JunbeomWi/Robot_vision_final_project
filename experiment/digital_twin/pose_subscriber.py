import csv
import time
import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker
from geometry_msgs.msg import PoseStamped

class PoseSubscriber(Node):
    def __init__(self):
        super().__init__('pose_subsriber')
        self.alpha = 0.3
        self.filtered_position = None
        self.last_received = None
        self.last_marker = None
        self.tracking_lost = False
        self.csv_file = open('experiment_data.csv', 'a', newline='')
        self.csv_writer = csv.writer(self.csv_file)
        if self.csv_file.tell() == 0:
            self.csv_writer.writerow([ 'Timestamp', 'Raw_X', 'Raw_Y', 'Raw_Z', 'Filtered_X', 'Filtered_Y', 'Filtered_Z', 'QX', 'QY', 'QZ', 'QW', 'Tracking_Status' ])
            self.csv_file.flush() 
        self.pub = self.create_publisher(Marker, '/visualization_marker', 10)
        self.sub = self.create_subscription(PoseStamped, '/object_pose', self.pose_callback, 10)
        self.timer = self.create_timer(0.5, self.check_tracking)

    def pose_callback(self, msg):
        self.last_received = self.get_clock().now()
        self.tracking_lost = False
        marker = Marker()
        marker.header = msg.header
        marker.ns = 'digital_twin'
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose = msg.pose
        p = msg.pose.position
        raw_x = p.x
        raw_y = p.y
        raw_z = p.z
        if self.filtered_position is None:
            self.filtered_position = [p.x, p.y, p.z]
        else:
            for i, v in enumerate([p.x, p.y, p.z]):
                self.filtered_position[i] += self.alpha * (v - self.filtered_position[i])
                marker.pose.position.x = self.filtered_position[0]
                marker.pose.position.y = self.filtered_position[1]
                marker.pose.position.z = self.filtered_position[2]
        marker.scale.x = 0.277
        marker.scale.y = 0.204
        marker.scale.z = 0.145

        marker.color.r = 0.0
        marker.color.g = 0.5
        marker.color.b = 1.0
        marker.color.a = 1.0

        self.last_marker = marker
        self.pub.publish(marker)
        self.csv_writer.writerow([ time.time(), raw_x, raw_y, raw_z, self.filtered_position[0], self.filtered_position[1], self.filtered_position[2], marker.pose.orientation.x, marker.pose.orientation.y, marker.pose.orientation.z, marker.pose.orientation.w, 'Detected'])
        self.csv_file.flush()

    def check_tracking(self):
        if self.last_received is None:
            return
        elapsed = self.get_clock().now() - self.last_received
        if elapsed.nanoseconds > 2000000000:
            if not self.tracking_lost:
                self.tracking_lost = True
                self.last_marker.color.r = 1.0
                self.last_marker.color.g = 1.0
                self.last_marker.color.b = 0.0
                self.pub.publish(self.last_marker)
                self.csv_writer.writerow([ time.time(), '', '', '', self.filtered_position[0], self.filtered_position[1],
                    self.filtered_position[2], self.last_marker.pose.orientation.x, self.last_marker.pose.orientation.y, self.last_marker.pose.orientation.z,
                    self.last_marker.pose.orientation.w, 'Lost'
                ])
                self.csv_file.flush()

def main():
    rclpy.init()
    node = PoseSubscriber()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
