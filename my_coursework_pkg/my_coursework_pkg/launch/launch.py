from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        Node(
            package='my_coursework_pkg',
            executable='explore_and_detect', 
            name='explore_and_detect',
            output='screen'
        )
    ])