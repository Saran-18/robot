#!/usr/bin/env python3
import rclpy
import random
import math
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient

class RandomExplorer(Node):
    def __init__(self):
        super().__init__('random_explorer')
        self.client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        # Map bounds (adjust to your world/map size)
        self.min_x = -2.0
        self.max_x =  2.0
        self.min_y = -2.0
        self.max_y =  2.0
        self.timer = self.create_timer(20.0, self.send_random_goal)  # every 20s

    def send_random_goal(self):
        if not self.client.server_is_ready():
            self.get_logger().info('Nav2 not ready yet')
            return
        gx = random.uniform(self.min_x, self.max_x)
        gy = random.uniform(self.min_y, self.max_y)
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.pose.position.x = gx
        pose.pose.position.y = gy
        pose.pose.orientation.w = 1.0
        goal = NavigateToPose.Goal()
        goal.pose = pose
        self.get_logger().info(f'Sending random goal: ({gx:.2f}, {gy:.2f})')
        self.client.send_goal_async(goal)

def main():
    rclpy.init()
    node = RandomExplorer()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()