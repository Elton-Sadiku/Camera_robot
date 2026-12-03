"""Print the 3D position of each egg found by yolo_ros (ros2/egg_yolo.launch.py) and publish the best one.

  python3 ros2/egg_xyz.py                                    # real: /yolo/detections_3d
  python3 ros2/egg_xyz.py --ros-args -r __ns:=/sim -p detections:=/sim/yolo/detections_3d

Publishes egg/point (geometry_msgs/PointStamped, egg centre in base_link, metres) for the highest-score egg,
egg/points (geometry_msgs/PoseArray) with EVERY accepted egg (several eggs; empty = none, used by the Isaac Sim twin),
egg/scores (std_msgs/Float32MultiArray) with the detection score of each egg in egg/points, in the same order,
and logs X, Y, Z plus the straight-line distance from the camera (camera_link) in cm.
Only eggs whose centre is 20 cm - 1 m from the camera count (-p min_distance_m:=0.20 -p max_distance_m:=1.0);
the others are ignored (closer than ~16 cm the D455 has no depth, past 1 m the egg is out of the arms' reach).
Also ignored: boxes whose real size (bbox3d.size from the depth) is not egg-like, 2-10 cm (egg: 44 x 57 mm),
and "egg" boxes scoring below min_score (0.70): a ping-pong ball next to the egg is sometimes called "egg" at
0.2-0.75 for single frames, while a real egg scores 0.77+ (median 0.92); such ghosts showed up as extra twin eggs.
"""

# ======================== SETTINGS (defaults; one run can override them: --ros-args -p name:=value) ========================
MIN_DISTANCE_M = 0.20     # eggs closer than this to the camera are ignored (the D455 has no depth below ~16 cm)
MAX_DISTANCE_M = 1.0      # eggs farther than this are ignored (out of the arms' reach)
MIN_EGG_SIZE_M = 0.02     # accepted real size of the box (an egg is 44 x 57 mm)
MAX_EGG_SIZE_M = 0.10
MIN_SCORE = 0.70          # "egg" boxes below this score are ignored (ball look-alikes score ~0.5; real eggs 0.77+)
SAME_OBJECT_M = 0.03      # an "egg" box within this of a "ball" box that scores at least as high = that ball, ignored
EGG_RADIUS_M = 0.022      # yolo_ros gives the egg's visible FRONT surface; the centre is this much further along
                          # the camera's line of sight (half the 44 mm egg width) - as free_detector does
DETECTIONS_TOPIC = "/yolo/detections_3d"
CAMERA_FRAME = "camera_link"
# ===========================================================================================================================
import math

import rclpy
from geometry_msgs.msg import Pose, PoseArray, PointStamped
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener
from yolo_msgs.msg import DetectionArray


class EggXYZ(Node):
    def __init__(self):
        super().__init__("egg_xyz")
        topic = self.declare_parameter("detections", DETECTIONS_TOPIC).value
        self.cam_frame = self.declare_parameter("camera_frame", CAMERA_FRAME).value
        self.d_min = float(self.declare_parameter("min_distance_m", MIN_DISTANCE_M).value)
        self.d_max = float(self.declare_parameter("max_distance_m", MAX_DISTANCE_M).value)
        self.s_min = float(self.declare_parameter("min_size_m", MIN_EGG_SIZE_M).value)
        self.s_max = float(self.declare_parameter("max_size_m", MAX_EGG_SIZE_M).value)
        self.score_min = float(self.declare_parameter("min_score", MIN_SCORE).value)
        self.offset = float(self.declare_parameter("surface_offset_m", EGG_RADIUS_M).value)
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.pub = self.create_publisher(PointStamped, "egg/point", 1)
        self.pub_all = self.create_publisher(PoseArray, "egg/points", 1)
        # the detection score of every egg in egg/points, same order (used to tell real eggs from look-alikes)
        self.pub_scores = self.create_publisher(Float32MultiArray, "egg/scores", 1)
        self.create_subscription(DetectionArray, topic, self.cb, 10)
        self.get_logger().info(f"listening on {topic}, eggs {100 * self.d_min:.0f}-{100 * self.d_max:.0f} cm "
                               f"from {self.cam_frame}, score >= {self.score_min:.2f}")

    def cb(self, msg: DetectionArray):
        eggs = []
        balls = [d for d in msg.detections if d.class_name == "ball" and d.bbox3d.frame_id]
        for d in msg.detections:
            if d.class_name != "egg" or not d.bbox3d.frame_id:
                continue
            if d.score < self.score_min:      # weak "egg" = usually a ball look-alike for a frame or two
                self.get_logger().info(f"egg box score {d.score:.2f} ignored (min {self.score_min:.2f})",
                                       throttle_duration_sec=1.0)
                continue
            c = d.bbox3d.center.position
            twin = next((b for b in balls if b.score >= d.score and math.dist(
                (c.x, c.y, c.z), (b.bbox3d.center.position.x, b.bbox3d.center.position.y,
                                  b.bbox3d.center.position.z)) < SAME_OBJECT_M), None)
            if twin is not None:              # the same object is also a (more sure) "ball" -> it is not an egg
                self.get_logger().info(f"egg box score {d.score:.2f} ignored: same object is 'ball' "
                                       f"{twin.score:.2f}", throttle_duration_sec=1.0)
                continue
            eggs.append(d)
        eggs.sort(key=lambda d: -d.score)
        best = True
        allp = PoseArray()
        allp.header.stamp, allp.header.frame_id = msg.header.stamp, "base_link"
        scores = Float32MultiArray()
        for d in eggs:
            c, frame = d.bbox3d.center.position, d.bbox3d.frame_id
            try:
                t = self.tf.lookup_transform(frame, self.cam_frame, Time()).transform.translation
            except Exception:  # TF not there yet: distance unknown, can't check the range
                continue
            dist = math.dist((c.x, c.y, c.z), (t.x, t.y, t.z))
            if dist > 1e-6:                   # surface -> centre: move along the camera ray by the egg radius
                k = (dist + self.offset) / dist
                c = type(c)(x=t.x + (c.x - t.x) * k, y=t.y + (c.y - t.y) * k, z=t.z + (c.z - t.z) * k)
                dist += self.offset
            if not self.d_min <= dist <= self.d_max:
                self.get_logger().info(f"egg at {100 * dist:.1f} cm ignored (range {100 * self.d_min:.0f}-"
                                       f"{100 * self.d_max:.0f} cm)", throttle_duration_sec=1.0)
                continue
            w, h = d.bbox3d.size.x, d.bbox3d.size.y
            if not (self.s_min <= max(w, h) <= self.s_max):
                self.get_logger().info(f"box {100 * w:.1f} x {100 * h:.1f} cm at {100 * dist:.1f} cm ignored (not egg-sized)",
                                       throttle_duration_sec=1.0)
                continue
            self.get_logger().info(f"egg{d.id and ' #' + d.id} score {d.score:.2f}: X {c.x:+.3f} Y {c.y:+.3f} "
                                   f"Z {c.z:+.3f} m in {frame}, {100 * dist:5.1f} cm from the camera")
            q = Pose()
            q.position.x, q.position.y, q.position.z = c.x, c.y, c.z
            q.orientation.w = 1.0
            allp.poses.append(q)
            scores.data.append(float(d.score))
            allp.header.frame_id = frame
            if best:
                best = False
                p = PointStamped()
                p.header.stamp, p.header.frame_id = msg.header.stamp, frame
                p.point.x, p.point.y, p.point.z = c.x, c.y, c.z
                self.pub.publish(p)
        self.pub_scores.publish(scores)   # first, so egg/points and the scores that belong to it arrive together
        self.pub_all.publish(allp)   # also when empty: the twin then knows there is no egg


def main():
    rclpy.init()
    node = EggXYZ()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()


if __name__ == "__main__":
    main()
