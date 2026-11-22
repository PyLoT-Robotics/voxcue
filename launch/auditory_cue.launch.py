"""常時発話検出ノード (auditory_cue_node) の起動。"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    params_file = os.path.join(
        get_package_share_directory("auditory_cues"), "config", "auditory_cue.yaml")
    return LaunchDescription([
        Node(
            package="auditory_cues",
            executable="auditory_cue_node",
            name="auditory_cue_node",
            output="screen",
            parameters=[params_file],
        ),
    ])
