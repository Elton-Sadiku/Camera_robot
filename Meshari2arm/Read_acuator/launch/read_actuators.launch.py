"""ros2 launch read_acuator read_actuators.launch.py [can_interface:=can0] [config:=/path/to/actuators.yaml]"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    default_config = os.path.join(get_package_share_directory("read_acuator"), "config", "actuators.yaml")
    return LaunchDescription([
        DeclareLaunchArgument("config", default_value=default_config, description="joint / CAN ID / motor table"),
        DeclareLaunchArgument("can_interface", default_value="can0", description="SocketCAN interface"),
        Node(
            package="read_acuator",
            executable="actuator_reader",
            name="actuator_reader",
            output="screen",
            parameters=[LaunchConfiguration("config"), {"can_interface": LaunchConfiguration("can_interface")}],
        ),
    ])
