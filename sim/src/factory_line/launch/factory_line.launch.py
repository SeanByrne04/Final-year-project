import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

NUM_PARTS = 5   # must match the magnets in urdf/factory_ur.urdf.xacro


def generate_launch_description():
    pkg = get_package_share_directory('factory_line')
    world = os.path.join(pkg, 'worlds', 'factory_line.sdf')
    robot = os.path.join(pkg, 'urdf', 'factory_ur.urdf.xacro')

    # Gazebo + UR5e + controllers, with our world and our robot (with the magnets)
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ur_simulation_gz'), 'launch', 'ur_sim_control.launch.py')),
        launch_arguments={
            'ur_type': 'ur5e',
            'world_file': world,
            'description_file': robot,
            'launch_rviz': 'false',
        }.items(),
    )

    # MoveIt + RViz, the same way ur_sim_moveit.launch.py starts it
    moveit = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(
            get_package_share_directory('ur_moveit_config'), 'launch', 'ur_moveit.launch.py')),
        launch_arguments={'ur_type': 'ur5e', 'use_sim_time': 'true', 'launch_rviz': 'true'}.items(),
    )

    # ROS -> Gazebo bridge for each part's magnet attach/detach commands
    topics = []
    for i in range(1, NUM_PARTS + 1):
        topics += [f'/part_{i}/attach@std_msgs/msg/Empty]gz.msgs.Empty',
                   f'/part_{i}/detach@std_msgs/msg/Empty]gz.msgs.Empty']
    bridge = Node(package='ros_gz_bridge', executable='parameter_bridge',
                  arguments=topics, output='screen')

    return LaunchDescription([sim, moveit, bridge])
