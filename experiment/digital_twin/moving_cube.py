import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker
import math

class MovingCube(Node):
    def __init__(self):
        super().__init__('moving_cube')
        self.pub = self.create_publisher(Marker, '/visualization_marker', 10)
        self.t = 0.0
        self.timer = self.create_timer(0.1, self.move_cube)

    def move_cube(self):
        marker = Marker()
        marker.header.frame_id  = 'world'
        marker.ns = 'digital_twin'
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD
        marker.pose.position.x = 2.0 * math.sin(self.t)
        marker.pose.position.y = 0.0
        marker.pose.position.z = 0.5
        marker.pose.orientation.z = math.sin(self.t / 2.0)
        marker.pose.orientation.w = math.cos(self.t / 2.0)
        marker.scale.x = 0.5
        marker.scale.y = 0.5
        marker.scale.z = 0.5
        marker.color.r = 0.0
        marker.color.g = 0.5
        marker.color.b = 1.0
        marker.color.a = 1.0
        self.pub.publish(marker)
        self.t += 0.1

def main():
    rclpy.init()
    node = MovingCube()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
