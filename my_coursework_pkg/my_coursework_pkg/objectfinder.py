#!/usr/bin/env python3
import rclpy
import math
import time
from rclpy.node import Node

from geometry_msgs.msg import Quaternion, PointStamped
from sensor_msgs.msg import Image, CameraInfo
from nav_msgs.msg import Odometry
from visualization_msgs.msg import Marker, MarkerArray

from cv_bridge import CvBridge
from tf2_ros import TransformListener, Buffer
from tf2_geometry_msgs import do_transform_point

import numpy as np
import cv2
import pyrealsense2 as rs


def quaternion_to_rpy(q: Quaternion):
    """Convert a quaternion into roll, pitch, and yaw (in radians)."""
    x, y, z, w = q.x, q.y, q.z, q.w
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2, sinp) if abs(sinp) >= 1 else math.asin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


class ObjectHunter(Node):
    """
    Detects red fire hydrants and green FIRST 2015 trash cans, computes 3D positions from RGB-D,
    transforms them into the map frame via TF, publishes RViz markers and announces targets to the
    explorer controller. Includes detection deduplication and adjustable HSV thresholds.
    """

    def __init__(self):
        super().__init__('object_hunter')

        # Parameters
        self.declare_parameter('camera_frame_id', 'camera_rgb_optical_frame')
        self.declare_parameter('map_frame_id', 'map')
        self.declare_parameter('safe_stop_distance', 0.6)   # meters; used by controller
        self.declare_parameter('min_contour_area', 400)      # pixels
        self.declare_parameter('depth_patch_radius', 3)      # pixels
        self.declare_parameter('dedup_distance', 0.5)        # meters
        self.declare_parameter('marker_ns', 'object_hunter')
        # HSV thresholds (tunable in demo)
        self.declare_parameter('green_lower', [40, 40, 40])
        self.declare_parameter('green_upper', [85, 255, 255])
        self.declare_parameter('red1_lower', [0, 80, 80])
        self.declare_parameter('red1_upper', [10, 255, 255])
        self.declare_parameter('red2_lower', [170, 80, 80])
        self.declare_parameter('red2_upper', [180, 255, 255])

        # Read parameters
        self.camera_frame_id = self.get_parameter('camera_frame_id').get_parameter_value().string_value
        self.map_frame_id = self.get_parameter('map_frame_id').get_parameter_value().string_value
        self.safe_stop_distance = self.get_parameter('safe_stop_distance').get_parameter_value().double_value
        self.min_contour_area = int(self.get_parameter('min_contour_area').get_parameter_value().integer_value)
        self.depth_patch_radius = int(self.get_parameter('depth_patch_radius').get_parameter_value().integer_value)
        self.dedup_distance = self.get_parameter('dedup_distance').get_parameter_value().double_value
        self.marker_ns = self.get_parameter('marker_ns').get_parameter_value().string_value

        self.green_lower = np.array(self.get_parameter('green_lower').get_parameter_value().double_array_value or [40, 40, 40])
        self.green_upper = np.array(self.get_parameter('green_upper').get_parameter_value().double_array_value or [85, 255, 255])
        self.red1_lower = np.array(self.get_parameter('red1_lower').get_parameter_value().double_array_value or [0, 80, 80])
        self.red1_upper = np.array(self.get_parameter('red1_upper').get_parameter_value().double_array_value or [10, 255, 255])
        self.red2_lower = np.array(self.get_parameter('red2_lower').get_parameter_value().double_array_value or [170, 80, 80])
        self.red2_upper = np.array(self.get_parameter('red2_upper').get_parameter_value().double_array_value or [180, 255, 255])

        # TF listener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        # Subscriptions (match your provided topics)
        self.sub_rgb = self.create_subscription(Image, '/camera_depth/image_raw', self.image_cb, 10)
        self.sub_depth = self.create_subscription(Image, '/camera_depth/depth/image_raw', self.depth_cb, 10)
        self.sub_caminfo = self.create_subscription(CameraInfo, '/camera_depth/camera_info', self.caminfo_cb, 10)
        self.sub_odom = self.create_subscription(Odometry, 'odom', self.odom_cb, 10)

        # Publishers
        self.marker_pub = self.create_publisher(MarkerArray, 'visualization_marker_array', 10)
        self.target_pub = self.create_publisher(PointStamped, 'hunt_target', 10)  # announced target in map frame

        # State
        self.bridge = CvBridge()
        self.rgb_image = None
        self.depth_image = None
        self.cam_info = None
        self.rs_intrinsics = None
        self.location = (0.0, 0.0, 0.0)
        self.orientation_yaw = 0.0
        self.detected_objects = []  # list of dicts {type, x, y, z}
        self.max_objects_to_find = 6

        # Processing timer
        self.timer = self.create_timer(0.2, self.process)

        self.get_logger().info('ObjectHunter ready: detecting red hydrants and green trash cans.')

    # Callbacks

    def image_cb(self, msg: Image):
        try:
            self.rgb_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'RGB conversion failed: {e}')

    def depth_cb(self, msg: Image):
        try:
            self.depth_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except Exception as e:
            self.get_logger().warn(f'Depth conversion failed: {e}')

    def caminfo_cb(self, msg: CameraInfo):
        self.cam_info = msg
        intr = rs.intrinsics()
        intr.width = msg.width
        intr.height = msg.height
        intr.ppx = msg.k[2]
        intr.ppy = msg.k[5]
        intr.fx = msg.k[0]
        intr.fy = msg.k[4]
        intr.model = rs.distortion.none
        intr.coeffs = [d for d in msg.d]
        self.rs_intrinsics = intr

    def odom_cb(self, msg: Odometry):
        self.location = (
            msg.pose.pose.position.x,
            msg.pose.pose.position.y,
            msg.pose.pose.position.z
        )
        _, _, yaw = quaternion_to_rpy(msg.pose.pose.orientation)
        self.orientation_yaw = yaw

    # Processing

    def process(self):
        if self.rgb_image is None or self.depth_image is None or self.cam_info is None:
            return
        if len(self.detected_objects) >= self.max_objects_to_find:
            return

        centroids_red, centroids_green = self.find_centroids(self.rgb_image)

        detections = []
        for (cx, cy) in centroids_red:
            d = self.depth_median(self.depth_image, cx, cy)
            if d is not None and d > 0.05:
                detections.append({'type': 'hydrant', 'pixel': (cx, cy), 'depth': d})
        for (cx, cy) in centroids_green:
            d = self.depth_median(self.depth_image, cx, cy)
            if d is not None and d > 0.05:
                detections.append({'type': 'trash_can', 'pixel': (cx, cy), 'depth': d})

        if not detections:
            return

        new_markers = []
        for det in detections:
            p_cam = self.deproject(det['pixel'], det['depth'])
            if p_cam is None:
                continue
            p_map = self.to_map(p_cam)
            if p_map is None:
                continue
            x, y, z = p_map
            obj_type = det['type']
            if self.is_new(obj_type, x, y, z):
                self.detected_objects.append({'type': obj_type, 'x': x, 'y': y, 'z': z})
                sphere, text = self.make_markers(obj_type, x, y, z)
                new_markers.extend([sphere, text])
                print(f'Found {obj_type} at map coords: ({x:.2f}, {y:.2f}, {z:.2f})')

                # Announce target for navigator (map frame)
                target = PointStamped()
                target.header.frame_id = self.map_frame_id
                target.header.stamp = self.get_clock().now().to_msg()
                target.point.x = x
                target.point.y = y
                target.point.z = 0.0
                self.target_pub.publish(target)

        if new_markers:
            ma = MarkerArray()
            ma.markers.extend(new_markers)
            self.marker_pub.publish(ma)

        # Optional debug overlay
        try:
            dbg = self.draw_debug(self.rgb_image, centroids_red, centroids_green)
            cv2.imshow('camera_debug', dbg)
            cv2.waitKey(1)
        except Exception:
            pass

    # Vision

    def find_centroids(self, bgr_image):
        hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)

        mask_green = cv2.inRange(hsv, self.green_lower, self.green_upper)
        mask_red = (
            cv2.inRange(hsv, self.red1_lower, self.red1_upper) |
            cv2.inRange(hsv, self.red2_lower, self.red2_upper)
        )

        kernel = np.ones((5, 5), np.uint8)
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_OPEN, kernel)
        mask_green = cv2.morphologyEx(mask_green, cv2.MORPH_CLOSE, kernel)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, kernel)
        mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_CLOSE, kernel)

        green = self.contour_centroids(mask_green)
        red = self.contour_centroids(mask_red)
        return red, green

    def contour_centroids(self, mask):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_contour_area:
                continue
            M = cv2.moments(cnt)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
                out.append((cx, cy))
        return out

    def depth_median(self, depth_img, cx, cy):
        r = self.depth_patch_radius
        h, w = depth_img.shape[:2]
        x0 = max(cx - r, 0)
        x1 = min(cx + r + 1, w)
        y0 = max(cy - r, 0)
        y1 = min(cy + r + 1, h)
        patch = depth_img[y0:y1, x0:x1].astype(np.float32)
        vals = patch.flatten()
        vals = vals[np.isfinite(vals)]
        vals = vals[vals > 0.0]
        if len(vals) == 0:
            return None
        return float(np.median(vals))

    # Geometry

    def deproject(self, pixel, depth_m):
        if self.rs_intrinsics is None:
            return None
        try:
            pt = rs.rs2_deproject_pixel_to_point(
                self.rs_intrinsics, [float(pixel[0]), float(pixel[1])], float(depth_m)
            )
            return pt  # [X, Y, Z] in camera frame
        except Exception as e:
            self.get_logger().warn(f'Deprojection failed: {e}')
            return None

    def to_map(self, cam_point_xyz):
        try:
            tf = self.tf_buffer.lookup_transform(
                self.map_frame_id, self.camera_frame_id, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.0)
            )
        except Exception:
            return None

        ps = PointStamped()
        ps.header.frame_id = self.camera_frame_id
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.point.x = float(cam_point_xyz[0])
        ps.point.y = float(cam_point_xyz[1])
        ps.point.z = float(cam_point_xyz[2])

        try:
            pw = do_transform_point(ps, tf)
            return (pw.point.x, pw.point.y, pw.point.z)
        except Exception as e:
            self.get_logger().warn(f'TF transform failed: {e}')
            return None

    # Dedup + markers

    def is_new(self, obj_type, x, y, z):
        for d in self.detected_objects:
            if d['type'] != obj_type:
                continue
            dx = d['x'] - x
            dy = d['y'] - y
            dz = d['z'] - z
            if math.sqrt(dx*dx + dy*dy + dz*dz) < self.dedup_distance:
                return False
        return True

    def make_markers(self, obj_type, x, y, z):
        # Sphere
        sphere = Marker()
        sphere.header.frame_id = self.map_frame_id
        sphere.header.stamp = self.get_clock().now().to_msg()
        sphere.ns = self.marker_ns
        sphere.id = int(time.time() * 1000) % 2_000_000_000
        sphere.type = Marker.SPHERE
        sphere.action = Marker.ADD
        sphere.pose.position.x = x
        sphere.pose.position.y = y
        sphere.pose.position.z = max(0.05, z)
        sphere.pose.orientation.w = 1.0
        sphere.scale.x = 0.20
        sphere.scale.y = 0.20
        sphere.scale.z = 0.20
        if obj_type == 'hydrant':
            sphere.color.r = 1.0; sphere.color.g = 0.1; sphere.color.b = 0.1
        else:
            sphere.color.r = 0.1; sphere.color.g = 1.0; sphere.color.b = 0.1
        sphere.color.a = 0.9
        sphere.lifetime = rclpy.duration.Duration(seconds=0.0).to_msg()

        # Text
        text = Marker()
        text.header.frame_id = self.map_frame_id
        text.header.stamp = sphere.header.stamp
        text.ns = self.marker_ns
        text.id = sphere.id + 1
        text.type = Marker.TEXT_VIEW_FACING
        text.action = Marker.ADD
        text.pose.position.x = x
        text.pose.position.y = y
        text.pose.position.z = sphere.pose.position.z + 0.25
        text.scale.z = 0.20
        text.color.r = sphere.color.r
        text.color.g = sphere.color.g
        text.color.b = sphere.color.b
        text.color.a = 1.0
        text.text = f'{obj_type}'

        return sphere, text

    def draw_debug(self, bgr, centroids_red, centroids_green):
        out = bgr.copy()
        for (cx, cy) in centroids_red:
            cv2.circle(out, (cx, cy), 7, (0, 0, 255), 2)
            cv2.putText(out, 'RED', (cx + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        for (cx, cy) in centroids_green:
            cv2.circle(out, (cx, cy), 7, (0, 255, 0), 2)
            cv2.putText(out, 'GREEN', (cx + 5, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return out


def main(args=None):
    rclpy.init(args=args)
    node = ObjectHunter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()