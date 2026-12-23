"""Factory line: spawn part on START -> MID -> PASS or FAIL table -> delete. Repeats per FLAGS."""
import math
import os
import re
import subprocess

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

from geometry_msgs.msg import Point, Pose, Quaternion
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (BoundingVolume, CollisionObject, Constraints, JointConstraint,
                             MoveItErrorCodes, OrientationConstraint, PositionConstraint)
from moveit_msgs.srv import GetCartesianPath, GetPositionIK
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Empty

# ---------------- The job: one entry per part (max 5, see NUM_PARTS) ----------------
FLAGS = ['PASS', 'FAIL', 'PASS', 'PASS', 'FAIL']
NUM_PARTS = 5          # must match the magnets in the xacro and the bridge in the launch file

# ---------------- Layout: must match worlds/factory_line.sdf ----------------
FRAME = 'base_link'
GROUP = 'ur_manipulator'
TIP = 'tool0'

TABLE_H = 0.15         # table top height (m)
CUBE = 0.05            # part edge length (m)
STATIONS = {           # name: (x, y, table size) in the robot's frame
    'START': (0.30, 0.55, 0.25),    # left, grey
    'MID':   (0.36, 0.00, 0.25),    # centre, yellow (x below about 0.34: upper arm hits this table when reaching PASS/FAIL)
    'PASS':  (0.22, -0.40, 0.20),   # right, near the robot, green
    'FAIL':  (0.44, -0.40, 0.20),   # right, further out, red
}

GRASP_Z = TABLE_H + CUBE + 0.01   # tool stops 1 cm above the part's top
PLACE_Z = GRASP_Z + 0.005         # release with the part 5 mm above the table
ABOVE_Z = GRASP_Z + 0.10          # approach / retreat height
SPAWN_Z = TABLE_H + CUBE / 2 + 0.002

PARK = {   # out of the way: swung back-left, elbow bent
    'shoulder_pan_joint': 2.4, 'shoulder_lift_joint': -1.57, 'elbow_joint': 1.57,
    'wrist_1_joint': -1.57, 'wrist_2_joint': -1.57, 'wrist_3_joint': 0.0,
}
READY = {  # tool pointing down above the line, a good start for straight-line moves
    'shoulder_pan_joint': 0.0, 'shoulder_lift_joint': -1.57, 'elbow_joint': 1.57,
    'wrist_1_joint': -1.57, 'wrist_2_joint': -1.57, 'wrist_3_joint': 0.0,
}

SPEED = 0.7            # fraction of max velocity / acceleration
REST_TIME = 1.0        # seconds the part sits on the middle table
DELETE_DELAY = 1.0     # seconds the part sits on the end table before it is deleted

PART_COLOURS = [       # (r, g, b) - each new part takes the next colour, looping round
    (0.15, 0.35, 0.9),   # blue
    (1.0, 0.5, 0.0),     # orange
    (0.55, 0.2, 0.8),    # purple
    (0.0, 0.8, 0.8),     # cyan
    (1.0, 0.4, 0.7),     # pink
]


# ---------------- small quaternion helpers ----------------
def quat_multiply(a, b):
    """a * b for geometry_msgs Quaternions."""
    return Quaternion(
        w=a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        x=a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        y=a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        z=a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w)


def quat_about_z(angle):
    return Quaternion(x=0.0, y=0.0, z=math.sin(angle / 2), w=math.cos(angle / 2))


class FactoryLine(Node):
    def __init__(self):
        super().__init__(
            'pick_place',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.move_client = ActionClient(self, MoveGroup, 'move_action')
        self.exec_client = ActionClient(self, ExecuteTrajectory, 'execute_trajectory')
        self.cart_client = self.create_client(GetCartesianPath, 'compute_cartesian_path')
        self.ik_client = self.create_client(GetPositionIK, 'compute_ik')
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.scene_pub = self.create_publisher(CollisionObject, '/collision_object', 10)
        self.attach_pubs = {}
        self.detach_pubs = {}
        for i in range(1, NUM_PARTS + 1):
            name = f'part_{i}'
            self.attach_pubs[name] = self.create_publisher(Empty, f'/{name}/attach', 10)
            self.detach_pubs[name] = self.create_publisher(Empty, f'/{name}/detach', 10)
        self.part_file = os.path.join(
            get_package_share_directory('factory_line'), 'models', 'part.sdf')
        self.world = None

    # ---------------- helpers ----------------
    def _wait(self, future):
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def pause(self, seconds):
        """Wait in simulation time."""
        end = self.get_clock().now() + Duration(seconds=seconds)
        while rclpy.ok() and self.get_clock().now() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def wait_for_subscribers(self, pub, name, timeout=30.0):
        waited = 0.0
        while rclpy.ok() and pub.get_subscription_count() == 0 and waited < timeout:
            rclpy.spin_once(self, timeout_sec=0.1)
            waited += 0.1
        if pub.get_subscription_count() == 0:
            self.get_logger().warn(f'Nothing is listening on {name} yet - continuing anyway')

    def tool_now(self):
        """Where the tool actually is right now (position and orientation), from TF."""
        for _ in range(200):
            rclpy.spin_once(self, timeout_sec=0.05)
            try:
                t = self.tf_buffer.lookup_transform(FRAME, TIP, Time())
                return t.transform.translation, t.transform.rotation
            except Exception:
                continue
        raise RuntimeError(f'Could not read the {TIP} position from TF')

    def pose(self, station, z):
        """Tool pose above a station: keep the tool's current tilt, turned by however
        far the arm swings to get there, so the wrist stays at its natural angle."""
        x, y, _ = STATIONS[station]
        pos, rot = self.tool_now()
        swing = math.atan2(y, x) - math.atan2(pos.y, pos.x)
        return Pose(position=Point(x=x, y=y, z=z), orientation=quat_multiply(quat_about_z(swing), rot))

    # ---------------- Gazebo: spawn / delete parts ----------------
    def _gz_service(self, service, reqtype, req):
        cmd = ['gz', 'service', '-s', service, '--reqtype', reqtype,
               '--reptype', 'gz.msgs.Boolean', '--timeout', '5000', '--req', req]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if 'data: true' not in out.stdout:
            raise RuntimeError(f'Gazebo call {service} failed: {out.stdout} {out.stderr}')

    def find_world(self):
        out = subprocess.run(['gz', 'service', '-l'], capture_output=True, text=True).stdout
        for line in out.splitlines():
            m = re.match(r'^/world/([^/]+)/create$', line.strip())
            if m:
                self.world = m.group(1)
                self.get_logger().info(f'Gazebo world: {self.world}')
                return
        raise RuntimeError('Could not find the Gazebo world - is the simulation running?')

    def spawn_part(self, name, index):
        x, y, _ = STATIONS['START']
        # Make a copy of the part model in this part's colour
        r, g, b = PART_COLOURS[(index - 1) % len(PART_COLOURS)]
        with open(self.part_file) as f:
            sdf = f.read().replace('0.15 0.35 0.9 1', f'{r} {g} {b} 1')
        part_path = os.path.join('/tmp', f'{name}.sdf')
        with open(part_path, 'w') as f:
            f.write(sdf)
        req = (f'name: "{name}" sdf_filename: "{part_path}" '
               f'pose {{ position {{ x: {x} y: {y} z: {SPAWN_Z} }} }}')
        self._gz_service(f'/world/{self.world}/create', 'gz.msgs.EntityFactory', req)
        self.get_logger().info(f'Spawned {name} on START')
        # The magnet grabs a part as soon as it appears, so let go of it straight away
        self.pause(1.0)
        self.release(name, log=False)
        self.release(name, log=False)

    def delete_part(self, name):
        req = f'name: "{name}" type: MODEL'
        self._gz_service(f'/world/{self.world}/remove', 'gz.msgs.Entity', req)
        self.get_logger().info(f'Deleted {name}')

    def grip(self, name):
        self.get_logger().info(f'GRIP {name}')
        self.attach_pubs[name].publish(Empty())
        self.pause(0.2)

    def release(self, name, log=True):
        if log:
            self.get_logger().info(f'RELEASE {name}')
        self.detach_pubs[name].publish(Empty())
        self.pause(0.2)

    # ---------------- MoveIt ----------------
    def _base_goal(self):
        goal = MoveGroup.Goal()
        req = goal.request
        req.group_name = GROUP
        req.num_planning_attempts = 10
        req.allowed_planning_time = 3.0
        req.max_velocity_scaling_factor = SPEED
        req.max_acceleration_scaling_factor = SPEED
        req.start_state.is_diff = True
        goal.planning_options.plan_only = False
        return goal

    def _run_move_group(self, goal, label, attempts=3):
        for attempt in range(1, attempts + 1):
            handle = self._wait(self.move_client.send_goal_async(goal))
            if not handle.accepted:
                raise RuntimeError(f'{label}: goal rejected by MoveIt')
            result = self._wait(handle.get_result_async()).result
            if result.error_code.val == MoveItErrorCodes.SUCCESS:
                return
            self.get_logger().warn(
                f'{label}: attempt {attempt} failed (code {result.error_code.val}), retrying')
        raise RuntimeError(f'{label}: MoveIt failed after {attempts} attempts')

    def wait_for_moveit(self):
        self.get_logger().info('Waiting for MoveIt...')
        self.move_client.wait_for_server()
        self.exec_client.wait_for_server()
        self.cart_client.wait_for_service()
        self.ik_client.wait_for_service()
        self.tool_now()
        self.get_logger().info('MoveIt ready')

    def add_tables(self):
        """Tell MoveIt where the tables are so it plans around them."""
        self.wait_for_subscribers(self.scene_pub, '/collision_object')
        for _ in range(3):  # repeat in case the first message is missed
            for name, (x, y, size) in STATIONS.items():
                obj = CollisionObject()
                obj.header.frame_id = FRAME
                obj.id = f'table_{name}'
                obj.primitives.append(SolidPrimitive(
                    type=SolidPrimitive.BOX, dimensions=[size, size, TABLE_H]))
                obj.primitive_poses.append(Pose(
                    position=Point(x=x, y=y, z=TABLE_H / 2), orientation=Quaternion(w=1.0)))
                obj.operation = CollisionObject.ADD
                self.scene_pub.publish(obj)
            self.pause(0.3)
        self.get_logger().info('Tables added to MoveIt planning scene')

    def solve_ik(self, pose):
        """MoveIt's joint angles for a tool pose, searching from where the arm is now."""
        req = GetPositionIK.Request()
        ik = req.ik_request
        ik.group_name = GROUP
        ik.ik_link_name = TIP
        ik.pose_stamped.header.frame_id = FRAME
        ik.pose_stamped.pose = pose
        ik.robot_state.is_diff = True
        ik.avoid_collisions = True
        ik.timeout = Duration(seconds=1.0).to_msg()
        res = self._wait(self.ik_client.call_async(req))
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        js = res.solution.joint_state
        return {n: p for n, p in zip(js.name, js.position) if n in READY}

    def move_to_pose(self, pose, label):
        """Free-space move: MoveIt IK near the current pose, then a planned joint move."""
        target = self.solve_ik(pose)
        if target is not None:
            try:
                self.move_to_joints(target, label)
                return
            except RuntimeError as err:
                self.get_logger().warn(str(err))
        self.get_logger().warn(f'{label}: joint target failed, planning to the pose')
        self.get_logger().info(f'Planning to {label}')
        goal = self._base_goal()

        pc = PositionConstraint()
        pc.header.frame_id = FRAME
        pc.link_name = TIP
        region = BoundingVolume()
        region.primitives.append(SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.005]))
        region.primitive_poses.append(Pose(position=pose.position, orientation=Quaternion(w=1.0)))
        pc.constraint_region = region
        pc.weight = 1.0

        oc = OrientationConstraint()
        oc.header.frame_id = FRAME
        oc.link_name = TIP
        oc.orientation = pose.orientation
        oc.absolute_x_axis_tolerance = 0.05
        oc.absolute_y_axis_tolerance = 0.05
        oc.absolute_z_axis_tolerance = math.pi   # any spin about the tool axis is fine
        oc.weight = 1.0

        goal.request.goal_constraints.append(
            Constraints(position_constraints=[pc], orientation_constraints=[oc]))
        self._run_move_group(goal, label)

    def move_to_joints(self, joints, label):
        self.get_logger().info(f'Moving to {label}')
        goal = self._base_goal()
        c = Constraints()
        for name, value in joints.items():
            c.joint_constraints.append(JointConstraint(
                joint_name=name, position=value,
                tolerance_above=0.01, tolerance_below=0.01, weight=1.0))
        goal.request.goal_constraints.append(c)
        self._run_move_group(goal, label)

    def move_line(self, pose, label, fallback=False):
        """Straight-line (Cartesian) move of the tool. With fallback, plan freely if blocked."""
        self.get_logger().info(f'Straight line: {label}')
        req = GetCartesianPath.Request()
        req.header.frame_id = FRAME
        req.start_state.is_diff = True
        req.group_name = GROUP
        req.link_name = TIP
        req.waypoints = [pose]
        req.max_step = 0.01
        req.avoid_collisions = True
        for field in ('max_velocity_scaling_factor', 'max_acceleration_scaling_factor'):
            if hasattr(req, field):          # only in newer MoveIt versions
                setattr(req, field, SPEED)
        res = self._wait(self.cart_client.call_async(req))
        if res.fraction < 0.99:
            if fallback:
                self.get_logger().warn(f'{label}: straight line blocked, planning instead')
                self.move_to_pose(pose, label)
                return
            raise RuntimeError(f'{label}: only {res.fraction:.0%} of the line is reachable')

        goal = ExecuteTrajectory.Goal()
        goal.trajectory = res.solution
        handle = self._wait(self.exec_client.send_goal_async(goal))
        if not handle.accepted:
            raise RuntimeError(f'{label}: trajectory rejected')
        result = self._wait(handle.get_result_async()).result
        if result.error_code.val != MoveItErrorCodes.SUCCESS:
            raise RuntimeError(f'{label}: execution error code {result.error_code.val}')

    # ---------------- pick / place building blocks ----------------
    def pick(self, name, station):
        self.move_line(self.pose(station, GRASP_Z), f'down to {name} on {station}')
        self.grip(name)
        self.move_line(self.pose(station, ABOVE_Z), f'lift from {station}')

    def place(self, name, station):
        self.move_line(self.pose(station, ABOVE_Z), f'above {station}', fallback=True)
        self.move_line(self.pose(station, PLACE_Z), f'lower onto {station}')
        self.release(name)
        self.move_line(self.pose(station, ABOVE_Z), f'retreat from {station}')

    # ---------------- the job ----------------
    def run_part(self, index, flag):
        name = f'part_{index}'
        self.get_logger().info(f'===== Part {index}/{len(FLAGS)}: {name} flagged {flag} =====')
        self.spawn_part(name, index)

        # START -> MID
        self.move_to_joints(READY, 'ready')
        self.move_line(self.pose('START', ABOVE_Z), 'above START', fallback=True)
        self.pick(name, 'START')
        self.place(name, 'MID')

        # Out of the way while the part rests
        self.move_to_joints(PARK, 'park (out of the way)')
        self.get_logger().info(f'{name} resting on MID for {REST_TIME} s')
        self.pause(REST_TIME)

        # MID -> PASS / FAIL
        self.move_to_joints(READY, 'ready')
        self.move_line(self.pose('MID', ABOVE_Z), 'above MID', fallback=True)
        self.pick(name, 'MID')
        self.place(name, flag)

        # Clear the end table
        self.move_to_joints(PARK, 'park')
        self.pause(DELETE_DELAY)
        self.delete_part(name)

    def run(self):
        bad = [f for f in FLAGS if f not in ('PASS', 'FAIL')]
        if bad:
            raise RuntimeError(f'FLAGS can only contain PASS or FAIL, found {bad}')
        if len(FLAGS) > NUM_PARTS:
            raise RuntimeError(f'FLAGS has {len(FLAGS)} entries but only {NUM_PARTS} magnets exist')

        self.find_world()
        self.wait_for_moveit()
        self.wait_for_subscribers(self.detach_pubs['part_1'], '/part_1/detach')
        self.add_tables()
        self.move_to_joints(PARK, 'park')

        for index, flag in enumerate(FLAGS, start=1):
            self.run_part(index, flag)

        self.get_logger().info(
            f'All done: {FLAGS.count("PASS")} PASS, {FLAGS.count("FAIL")} FAIL')


def main():
    rclpy.init()
    node = FactoryLine()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    except RuntimeError as err:
        node.get_logger().error(str(err))
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
