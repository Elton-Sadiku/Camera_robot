"""The two ENDS of the egg (right and left tip) in 3D, plus its centre, length, width and rotation.

Run next to the detection (scripts/start_all.sh real or twin, the YOLO path):
  source ./env.sh && python3 scripts/egg_ends.py
  -> every second:  right end X, Y, Z   left end X, Y, Z   centre   length / width (cm)   yaw (deg)
     and publishes egg/ends (geometry_msgs/PoseArray: [right end, left end], base_link)

How: the depth pixels inside the egg's box are turned into 3D points (camera calibration) and moved to base_link
(TF). The table is a plane fitted to the points around the egg's box; points inside the box more than
EGG_MIN_ABOVE_TABLE above that plane (and not far behind the egg) are the egg.
The egg's long axis is the main direction of those points seen from above (PCA); the two ends are the egg points
farthest along that axis in each direction. "Right" / "left" are as seen from the robot (base_link: +X = left).
Check with a tape: the length should be about 5.7 cm (hen egg 57 x 44 mm), each end where you measure it.
The camera sees the egg from above-front, so the far underside is hidden: ends and length can come out a few mm
short. Best for an egg LYING on the table.
"""

# ======================== SETTINGS ======================================================================================
DETECTIONS_TOPIC = "/yolo/detections_3d"     # YOLO path (egg boxes in the colour image)
DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color"   # depth aligned to the colour image + camera_info
TARGET_FRAME = "base_link"
BOX_MARGIN = 0.10           # widen the box by 10 % on each side, so the egg's tips are inside
EGG_MIN_ABOVE_TABLE = 0.004  # m: a point this far above the table belongs to the egg
MAX_EGG_HEIGHT = 0.07       # m: higher than this above the table = not the egg (hand, background)
MAX_EGG_DEPTH = 0.07        # m: farther than this behind the egg's nearest point = table / wall behind it
END_PERCENTILE = 2.0        # ends = 2 % / 98 % along the axis (ignores single noisy pixels)
PRINT_EVERY_S = 1.0         # print interval
AVERAGE_FRAMES = 10         # results are averaged over this many frames (still egg -> mm precision)
# =========================================================================================================================
import math
from collections import deque

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import Buffer, TransformListener
from yolo_msgs.msg import DetectionArray


def quat_rotate(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return 2.0 * (v @ u)[:, None] * u + (w * w - u @ u) * v + 2.0 * w * np.cross(u, v)


def stamp_s(s):
    return s.sec + s.nanosec * 1e-9


class EggEnds(Node):
    def __init__(self):
        super().__init__("egg_ends")
        self.br, self.tf = CvBridge(), Buffer()
        TransformListener(self.tf, self)
        self.depths, self.info = deque(maxlen=15), None
        self.hist = deque(maxlen=AVERAGE_FRAMES)
        self.last_print = 0.0
        self.pub = self.create_publisher(PoseArray, "egg/ends", 1)
        self.create_subscription(Image, f"{DEPTH_TOPIC}/image_raw", lambda m: self.depths.append(m),
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, f"{DEPTH_TOPIC}/camera_info", self.on_info, qos_profile_sensor_data)
        self.create_subscription(DetectionArray, DETECTIONS_TOPIC, self.on_dets, 10)
        self.get_logger().info(f"egg ends from {DETECTIONS_TOPIC} + {DEPTH_TOPIC} (lay the egg on the table)")

    def on_info(self, m):
        self.info = m

    def on_dets(self, msg):
        eggs = [d for d in msg.detections if d.class_name == "egg"]
        if not eggs or not self.depths or self.info is None:
            return
        d = max(eggs, key=lambda e: e.score)
        t = stamp_s(msg.header.stamp)
        dm = min(self.depths, key=lambda m: abs(stamp_s(m.header.stamp) - t))      # depth of the same image
        depth = self.br.imgmsg_to_cv2(dm).astype(np.float32)
        depth *= 0.001 if dm.encoding == "16UC1" else 1.0
        try:
            tr = self.tf.lookup_transform(TARGET_FRAME, self.info.header.frame_id, Time()).transform
        except Exception:
            return
        cx, cy = d.bbox.center.position.x, d.bbox.center.position.y
        w, h = d.bbox.size.x * (1 + 2 * BOX_MARGIN), d.bbox.size.y * (1 + 2 * BOX_MARGIN)
        H, W = depth.shape
        u0, u1 = int(max(cx - w / 2, 0)), int(min(cx + w / 2, W))
        v0, v1 = int(max(cy - h / 2, 0)), int(min(cy + h / 2, H))
        v, u = np.mgrid[v0:v1, u0:u1]
        z = depth[v0:v1, u0:u1]
        ok = np.isfinite(z) & (z > 0.1) & (z < 2.0)
        if ok.sum() < 30:
            return
        k = self.info.k
        pc = np.stack([(u[ok] - k[2]) / k[0] * z[ok], (v[ok] - k[5]) / k[4] * z[ok], z[ok]], 1)
        q, tt = tr.rotation, tr.translation
        p = quat_rotate((q.x, q.y, q.z, q.w), pc) + [tt.x, tt.y, tt.z]          # points in base_link
        # the table as a PLANE (it may slope a few mm over the box): fitted to the ring of points around the
        # egg's box (inside the widened box, outside the detector's box)
        bw, bh = d.bbox.size.x / 2, d.bbox.size.y / 2
        inside = (np.abs(u[ok] - cx) <= bw) & (np.abs(v[ok] - cy) <= bh)
        ring = p[~inside]
        if len(ring) < 20:
            return
        A = np.c_[ring[:, 0], ring[:, 1], np.ones(len(ring))]
        coef = np.linalg.lstsq(A, ring[:, 2], rcond=None)[0]
        for _ in range(2):                                                    # drop egg points from the ring
            res = ring[:, 2] - A @ coef
            keep = res < np.percentile(res, 70)
            coef = np.linalg.lstsq(A[keep], ring[keep, 2], rcond=None)[0]
        height = p[:, 2] - np.c_[p[:, 0], p[:, 1], np.ones(len(p))] @ coef      # height above the table plane
        front = np.percentile(pc[inside, 2], 10) if inside.any() else np.inf   # nearest egg surface (camera depth)
        egg_mask = inside & (height > EGG_MIN_ABOVE_TABLE) & (height < MAX_EGG_HEIGHT) & \
            (pc[:, 2] < front + MAX_EGG_DEPTH)                                 # not the table / wall behind it
        egg = p[egg_mask]
        table = float(np.median(ring[:, 2]))
        if len(egg) < 20:
            return
        xy = egg[:, :2] - egg[:, :2].mean(0)
        axis = np.linalg.svd(xy, full_matrices=False)[2][0]                    # long axis (from above)
        if axis[0] < 0:                                                        # +X = robot's left
            axis = -axis
        s = xy @ axis
        lo, hi = np.percentile(s, [END_PERCENTILE, 100 - END_PERCENTILE])
        left = egg[np.argmin(np.abs(s - hi))]                                  # +X end = left
        right = egg[np.argmin(np.abs(s - lo))]
        across = xy @ np.array([-axis[1], axis[0]])
        width = np.percentile(across, 100 - END_PERCENTILE) - np.percentile(across, END_PERCENTILE)
        yaw = math.degrees(math.atan2(axis[1], axis[0]))
        self.hist.append(np.concatenate([right, left, [hi - lo, width, yaw, table]]))
        out = PoseArray()
        out.header.stamp, out.header.frame_id = msg.header.stamp, TARGET_FRAME
        for e in (right, left):
            pose = Pose()
            pose.position.x, pose.position.y, pose.position.z = map(float, e)
            pose.orientation.w = 1.0
            out.poses.append(pose)
        self.pub.publish(out)
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self.last_print >= PRINT_EVERY_S:
            self.last_print = now
            a = np.median(np.array(self.hist), axis=0)
            r, l = a[0:3], a[3:6]
            c = (r + l) / 2
            self.get_logger().info(
                f"egg {d.score:.2f}  RIGHT end X {r[0]:+.3f} Y {r[1]:+.3f} Z {r[2]:+.3f}   "
                f"LEFT end X {l[0]:+.3f} Y {l[1]:+.3f} Z {l[2]:+.3f}   centre X {c[0]:+.3f} Y {c[1]:+.3f} Z {c[2]:+.3f}"
                f"   length {100 * a[6]:.1f} cm  width {100 * a[7]:.1f} cm  yaw {a[8]:+.0f} deg  "
                f"(m in {TARGET_FRAME}; table Z {a[9]:.3f}, "
                f"{len(self.hist)} frames)")


def main():
    rclpy.init()
    n = EggEnds()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()


if __name__ == "__main__":
    main()
