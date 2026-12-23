import rclpy
from rclpy.node import Node
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration

JOINTS = [
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
]

class MoveArm(Node):
    def __init__(self):
        super().__init__("move_arm")
        self.pub = self.create_publisher(
            JointTrajectory, "/scaled_joint_trajectory_controller/joint_trajectory", 10)
        self.poses = [
            [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],   # ready pose
            [1.0, -1.2, 1.2, -1.57, -1.57, 0.5],     # rotated
        ]
        self.i = 0
        self.create_timer(4.0, self.send)

    def send(self):
        msg = JointTrajectory()
        msg.joint_names = JOINTS
        pt = JointTrajectoryPoint()
        pt.positions = self.poses[self.i % len(self.poses)]
        pt.time_from_start = Duration(sec=3)
        msg.points = [pt]
        self.pub.publish(msg)
        self.get_logger().info(f"Sent pose {self.i % len(self.poses)}")
        self.i += 1

def main():
    rclpy.init()
    node = MoveArm()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()

if __name__ == "__main__":
    main()
