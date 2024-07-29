import rclpy
from rclpy.node import Node
import numpy as np
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Float32
from geometry_msgs.msg import (
    PoseStamped,
    Pose,
    Quaternion,
    PoseArray,
    PointStamped,
    Twist,
    Point,
    TwistWithCovarianceStamped,
    PoseWithCovarianceStamped,
)
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.cm import ScalarMappable
from matplotlib.backend_bases import KeyEvent
import matplotlib.image as mpimg
from .ParticleFilter import *
from .ParticleEER import *
from scipy.interpolate import griddata
from ament_index_python.packages import get_package_share_directory


def quaternion_to_euler(z, w):
    z = np.array(z)
    w = np.array(w)

    t0 = +2.0 * (w * z + 0.0 * 0.0)
    t1 = +1.0 - 2.0 * (0.0 * 0.0 + z * z)
    euler_z = np.arctan2(t0, t1)

    return euler_z.tolist() if isinstance(z, list) else euler_z


class MagNavViz(Node):
    def __init__(self):
        super().__init__("mag_nav_viz")
        robot_namespace = self.declare_parameter("robot_namespace", "leo").value

        self.timer_period = 0.01
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

        self.subscribers = [
            self.create_subscription(
                PoseStamped, f"/{robot_namespace}/enu/pose", self.robot_pose_callback, 1
            ),
            self.create_subscription(
                PoseStamped, f"/{robot_namespace}/goal_pose", self.goal_pose_callback, 1
            ),
            self.create_subscription(
                PoseWithCovarianceStamped,
                f"/{robot_namespace}/estimated_pose",
                self.est_state_callback,
                1,
            ),
            self.create_subscription(
                PoseArray, "/pf/particles", self.particles_callback, 1
            ),
            self.create_subscription(
                PoseArray, "/pf/weights", self.weights_callback, 1
            ),
            self.create_subscription(PoseArray, "/eer/particles", self.eer_callback, 1),
            self.create_subscription(
                PoseArray, "/eer/weights", self.eer_weights_callback, 1
            ),
            self.create_subscription(
                PoseArray, "/eer/array", self.eer_array_callback, 1
            ),
            self.create_subscription(
                PoseStamped, "/eer/current_entropy", self.current_entropy_callback, 1
            ),
            self.create_subscription(PoseStamped, "/pf/dt", self.dt_callback, 1),
            self.create_subscription(Bool, "/pf/update", self.update_callback, 10),
            self.create_subscription(Bool, "/pf/resample", self.resample_callback, 10),
            self.create_subscription(Float32, "/eer/W_eer", self.w_eer_callback, 1),
            self.create_subscription(Float32, "/eer/W_dist", self.w_dist_callback, 1),
            self.create_subscription(
                Twist, f"/{robot_namespace}/cmd_vel", self.cmd_vel_callback, 1
            ),
        ]
        self.info_viz = self.declare_parameter("info_viz",False).value
        map_file = self.declare_parameter("data_file", "data.csv").value
        self.cov = np.zeros((3, 3))
        self.pf = ParticleFilter(
            data_file=get_package_share_directory("info_magnav") + "/data/" + map_file
        )
        self.pf_particles = np.zeros((3, 1))
        self.pf_weights = np.zeros((1, 1))
        self.eer_weights = np.zeros((1, 1))
        self.eer_array = np.zeros((3, 1))
        self.robot_pose = None
        self.robot_pose2 = np.zeros((3, 1))
        self.est_state = np.zeros((3, 1))
        self.y_k = np.zeros((3, 1))
        self.goal_pose = np.zeros((3, 1))
        self.eer_points = np.zeros((3, 1))
        self.counter = 0.0
        self.distance_error = np.zeros((1, 1))
        self.time_data = np.zeros((1, 1))
        self.entropy_data = np.zeros((1, 1))
        self.pose_plot = np.empty((2, 0))
        self.u = np.zeros((2, 1))
        self.angular_array = np.zeros((1, 1))
        self.cov_array_x = np.zeros((1, 1))
        self.cov_array_y = np.zeros((1, 1))
        self.det_cov_array = np.zeros((1, 1))
        self.angular = 0.0
        self.current_entropy = None
        self.w_dist = 0.0
        self.w_eer = 0.0
        self.dt = 0.0
        map_img_file = self.declare_parameter("map_img_file", "viridis_map.png").value
        self.mag_img = mpimg.imread(
            fname=get_package_share_directory("info_magnav") + "/data/" + "mag.png"
        )
        self.map_img = mpimg.imread(
            fname=get_package_share_directory("info_magnav") + "/data/" + map_img_file
        )
        self.angle_min = self.declare_parameter("angle_min", -20).value
        self.angle_max = self.declare_parameter("angle_max", 20).value
        self.flag = False
        self.resample = False

        plt.ion()
        self.fig, (self.ax1, self.ax2_det) = plt.subplots(1, 2, figsize=(16, 9))
        self.ax2 = [self.ax2_det.twinx(), self.ax2_det.twinx(), self.ax2_det.twinx()]
        self.ax1.imshow(self.map_img, extent=[-3.0, 3.0, -1.75, 1.75])
        self.ax1.set_aspect(1)
        self.fig.canvas.set_window_title("Particle Filter")
        self.ax1.set_title("Robot Pose")
        self.ax1.set_xlabel("X")
        self.ax1.set_ylabel("Y")
        self.ax1.grid()
        self.ax1.set_xlim(self.pf.map_x_dimensions)
        self.ax1.set_ylim(self.pf.map_y_dimensions)
        plt.colorbar(ScalarMappable(cmap="inferno"), ax=self.ax1, label="Weights")
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        self.map = np.array([[]])

    def timer_callback(self):
        self.map_plot()

    def robot_pose_callback(self, msg):
        x, y = msg.pose.position.x, msg.pose.position.y
        yaw = np.mod(
            quaternion_to_euler(msg.pose.orientation.z, msg.pose.orientation.w),
            2 * np.pi,
        )
        self.robot_pose = np.array([[x, y, yaw]]).T

    def est_state_callback(self, msg):
        x, y = msg.pose.pose.position.x, msg.pose.pose.position.y
        yaw = quaternion_to_euler(
            msg.pose.pose.orientation.z, msg.pose.pose.orientation.w
        )
        self.est_state = np.array([[x, y, yaw]]).T

        cov = np.array(msg.pose.covariance).reshape(6, 6)
        self.cov = cov[np.ix_([0, 1, 5], [0, 1, 5])]

    def goal_pose_callback(self, msg):
        x, y = msg.pose.position.x, msg.pose.position.y
        yaw = quaternion_to_euler(msg.pose.orientation.z, msg.pose.orientation.w)
        self.goal_pose = np.array([[x, y, yaw]]).T

    def particles_callback(self, msg):
        positions = np.array([[pose.position.x, pose.position.y] for pose in msg.poses])
        euler_angles = np.array(
            [
                quaternion_to_euler(pose.orientation.z, pose.orientation.w)
                for pose in msg.poses
            ]
        )
        self.pf_particles = np.vstack((positions.T, euler_angles))

    def weights_callback(self, msg):
        self.pf_weights = np.array([pose.position.x for pose in msg.poses]).reshape(
            1, -1
        )

    def eer_weights_callback(self, msg):
        self.eer_weights = np.array([pose.position.x for pose in msg.poses]).reshape(
            1, -1
        )

    def eer_array_callback(self, msg):
        positions = np.array([[pose.position.x, pose.position.y] for pose in msg.poses])
        euler_angles = np.array(
            [
                quaternion_to_euler(pose.orientation.z, pose.orientation.w)
                for pose in msg.poses
            ]
        )
        self.eer_array = np.vstack((positions.T, euler_angles))

    def eer_callback(self, msg):
        positions = np.array([[pose.position.x, pose.position.y] for pose in msg.poses])
        euler_angles = np.array(
            [
                quaternion_to_euler(pose.orientation.z, pose.orientation.w)
                for pose in msg.poses
            ]
        )
        self.eer_points = np.vstack((positions.T, euler_angles))

    def current_entropy_callback(self, msg):
        self.current_entropy = msg.pose.position.x

    def dt_callback(self, msg):
        self.dt = msg.pose.position.x

    def update_callback(self, msg):
        self.flag = msg.data

    def resample_callback(self, msg):
        self.resample = msg.data

    def w_eer_callback(self, msg):
        self.w_eer = msg.data

    def w_dist_callback(self, msg):
        self.w_dist = msg.data

    def cmd_vel_callback(self, msg):
        self.u = np.array([[msg.linear.x], [msg.angular.z]])

    def map_plot(self):
        self.ax1.clear()
        self.ax1.imshow(self.map_img, extent=[-3.0, 3.0, -1.75, 1.75])
        self.ax1.set_title("Robot Pose")
        self.ax1.set_xlabel("X")
        self.ax1.set_ylabel("Y")
        self.ax1.grid()
        self.ax1.set_xlim(self.pf.map_x_dimensions)
        self.ax1.set_ylim(self.pf.map_y_dimensions)
        plt.colorbar(ScalarMappable(cmap="inferno"), ax=self.ax1, label="Weights")

        self.ax1.plot(
            self.pf_particles[0, :],
            self.pf_particles[1, :],
            "bo",
            markersize=5,
            alpha=0.5,
        )
        for i, weight in enumerate(self.pf_weights[0, :]):
            color = plt.cm.inferno(weight)
            self.ax1.plot(
                self.pf_particles[0, i],
                self.pf_particles[1, i],
                "bo",
                markersize=5,
                color=color,
                alpha=0.5,
            )

        if self.robot_pose is not None:
            self.ax1.plot(self.robot_pose[0], self.robot_pose[1], "ro", markersize=10)
            dx, dy = np.cos(self.robot_pose[2]), np.sin(self.robot_pose[2])
            self.ax1.arrow(
                self.robot_pose[0],
                self.robot_pose[1],
                dx,
                dy,
                head_width=0.05,
                head_length=0.1,
                fc="r",
                ec="r",
            )

        self.ax1.plot(self.est_state[0], self.est_state[1], "go", markersize=10)
        self.ax1.plot(self.goal_pose[0], self.goal_pose[1], "ko", markersize=10)

        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def on_key_press(self, event: KeyEvent):
        if event.key == "q":
            rclpy.shutdown()
            plt.close("all")


def main(args=None):
    rclpy.init(args=args)
    mag_nav_viz = MagNavViz()
    rclpy.spin(mag_nav_viz)
    mag_nav_viz.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
