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
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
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
    """Node Description"""

    def __init__(self):
        super().__init__("mag_nav_viz")
        robot_namespace = self.declare_parameter("robot_namespace", "robot").value
        ##
        # Timers
        ########################################################
        self.timer_period = 0.01  # seconds
        self.timer = self.create_timer(self.timer_period, self.timer_callback)
        ########################################################
        ##
        # Subscribers
        ########################################################
        # True Robot Pose Subscriber
        self.robot_pose_sub = self.create_subscription(
            msg_type=PoseStamped,
            topic=f"/{robot_namespace}/enu/pose",
            callback=self.robot_pose_callback,
            qos_profile=1,
        )
        # Goal Pose Subscriber
        self.goal_pose_sub = self.create_subscription(
            msg_type=PoseStamped,
            topic=f"/{robot_namespace}/goal_pose",
            callback=self.goal_pose_callback,
            qos_profile=1,
        )
        # Estimated Pose Subscriber
        self.est_pose_sub = self.create_subscription(
            msg_type=PoseWithCovarianceStamped,
            topic=f"/{robot_namespace}/estimated_pose",
            callback=self.est_state_callback,
            qos_profile=1,
        )
        # Localization Particle Filter Subscriber
        self.pf_sub = self.create_subscription(
            msg_type=PoseArray,
            topic=f"/{robot_namespace}/pf/particles",
            callback=self.particles_callback,
            qos_profile=1,
        )
        # Localization Weights Subscriber
        self.weights_sub = self.create_subscription(
            msg_type=PoseArray,
            topic=f"/{robot_namespace}/pf/weights",
            qos_profile=1,
            callback=self.weights_callback,
        )
        # EER Particle Filter Subscriber
        self.eer_pf_sub = self.create_subscription(
            msg_type=PoseArray,
            topic="/eer/particles",
            qos_profile=1,
            callback=self.eer_callback,
        )
        # EER Particle Weights Subscriber
        self.eer_weights_pub = self.create_subscription(
            msg_type=PoseArray,
            topic="/eer/weights",
            qos_profile=1,
            callback=self.eer_weights_callback,
        )
        # EER Array Subscriber
        self.eer_array_pub = self.create_subscription(
            msg_type=PoseArray,
            topic="/eer/array",
            qos_profile=1,
            callback=self.eer_array_callback,
        )
        # Current Entropy Subscriber
        self.current_entropy_pub = self.create_subscription(
            msg_type=PointStamped,
            topic=f"{robot_namespace}/pf/entropy",
            qos_profile=1,
            callback=self.current_entropy_callback,
        )
        # dt Subscriber
        self.dt_pub = self.create_subscription(
            msg_type=PoseStamped,
            topic=f"/{robot_namespace}/pf/dt",
            qos_profile=1,
            callback=self.dt_callback,
        )

        # Update Boolean Subscriber
        self.update_sub = self.create_subscription(
            msg_type=Bool,
            topic="/pf/update",
            qos_profile=10,
            callback=self.update_callback,
        )
        # Resample Boolean Subscriber
        self.resample_sub = self.create_subscription(
            msg_type=Bool,
            topic="/pf/resample",
            qos_profile=10,
            callback=self.resample_callback,
        )
        # W_eer Subscriber
        self.w_eer_sub = self.create_subscription(
            msg_type=Float32,
            topic="/eer/W_eer",
            qos_profile=1,
            callback=self.w_eer_callback,
        )
        # W_dist Subscriber
        self.w_dist_sub = self.create_subscription(
            msg_type=Float32,
            topic="/eer/W_dist",
            qos_profile=1,
            callback=self.w_dist_callback,
        )

        # CMD_VEL Subscriber
        self.cmd_vel_sub = self.create_subscription(
            msg_type=Twist,
            topic=f"/{robot_namespace}/cmd_vel",
            qos_profile=1,
            callback=self.cmd_vel_callback,
        )

        ########################################################
        ##
        # Variables
        map_file = self.declare_parameter("data_file", "april_map.csv").value
        self.cov = np.zeros((3, 3))
        self.pf = ParticleFilter(
            data_file=get_package_share_directory("magnav_viz")
            + "/data/"
            + map_file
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
        map_img_file = self.declare_parameter(
            "map_img_file", "april_map_2024-07_03.png"
        ).value
        self.mag_img = mpimg.imread(
            fname=get_package_share_directory("magnav_viz")
            + "/data/"
            + "mag.png"
        )

        self.map_img = mpimg.imread(
            fname=get_package_share_directory("magnav_viz")
            + "/data/"
            + map_img_file
        )
        self.angle_min = self.declare_parameter("angle_min", -20).value
        self.angle_max = self.declare_parameter("angle_max", 20).value

        self.flag = False
        self.resample = False

        ########################################################
        ##
        # Plotting
        plt.ion()  # Enable interactive mode for live plotting
        self.fig = plt.figure(constrained_layout=True, figsize=(16, 9))
        subfigs = self.fig.subfigures(1, 2)
        self.ax1 = subfigs[0].subplots()
        self.ax2 = subfigs[1].subplots(3, 1)
        self.ax2_det = self.ax2[2].twinx()
        self.ax1.imshow(self.map_img, extent=[-3.0, 3.0, -1.75, 1.75])
        self.ax1.set_aspect(10 / 8)
        self.fig.canvas.manager.set_window_title("Particle Filter")

        # Plotting magnetic map as 2d contour
        self.ax1.set_title("Robot Pose")
        self.ax1.set_xlabel("X")
        self.ax1.set_ylabel("Y")
        self.ax1.grid()
        self.get_logger().info("Loading Magnetic Map")
        self.get_logger().info(
            f"Map Size: x= {self.pf.map_x_dimensions}, y = {self.pf.map_y_dimensions}"
        )
        self.ax1.set_xlim(self.pf.map_x_dimensions)
        self.ax1.set_ylim(self.pf.map_y_dimensions)
        # adding colorbar
        cbar = plt.colorbar(
            mappable=ScalarMappable(cmap="inferno"),
            ax=self.ax1,
            label="Weights",
        )
        self.fig.canvas.mpl_connect("key_press_event", self.on_key_press)
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        self.map = np.array([[]])
        ########################################################

    def timer_callback(self):
        self.map_plot()

    def robot_pose_callback(self, msg):
        x = msg.pose.position.x
        y = msg.pose.position.y
        yaw = quaternion_to_euler(
            msg.pose.orientation.z, msg.pose.orientation.w
        )
        # Wrap yaw to [0, 2pi]
        yaw = np.mod(yaw, 2 * np.pi)
        self.robot_pose = np.array([[x, y, yaw]]).T

    def est_state_callback(self, msg):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        yaw = quaternion_to_euler(
            msg.pose.pose.orientation.z, msg.pose.pose.orientation.w
        )
        self.est_state = np.array([[x, y, yaw]]).T

        self.cov[0, 0] = msg.pose.covariance[0]
        self.cov[0, 1] = msg.pose.covariance[1]
        self.cov[0, 2] = msg.pose.covariance[5]
        self.cov[1, 0] = msg.pose.covariance[6]
        self.cov[1, 1] = msg.pose.covariance[7]
        self.cov[1, 2] = msg.pose.covariance[11]
        self.cov[2, 0] = msg.pose.covariance[30]
        self.cov[2, 1] = msg.pose.covariance[31]
        self.cov[2, 2] = msg.pose.covariance[35]

    def goal_pose_callback(self, msg):
        x = msg.pose.position.x
        y = msg.pose.position.y
        yaw = quaternion_to_euler(
            msg.pose.orientation.z, msg.pose.orientation.w
        )
        self.goal_pose = np.array([[x, y, yaw]]).T

    def particles_callback(self, msg):
        # Extract positions and orientations from msg.poses
        positions = np.array(
            [[pose.position.x, pose.position.y] for pose in msg.poses]
        )
        orientations = np.array(
            [[pose.orientation.z, pose.orientation.w] for pose in msg.poses]
        )

        # Calculate Euler angles for orientations
        euler_angles = np.array(
            [
                quaternion_to_euler(orientation[0], orientation[1])
                for orientation in orientations
            ]
        )

        # Stack positions and Euler angles vertically to form pf_particles
        self.pf_particles = np.vstack((positions.T, euler_angles))

    def weights_callback(self, msg):
        positions_x = np.array([pose.position.x for pose in msg.poses])
        self.pf_weights = positions_x.reshape(1, -1)

    def eer_weights_callback(self, msg):
        positions_x = np.array([pose.position.x for pose in msg.poses])
        self.eer_weights = positions_x.reshape(1, -1)

    def eer_array_callback(self, msg):
        # Extract positions and orientations from msg.poses
        positions = np.array(
            [[pose.position.x, pose.position.y] for pose in msg.poses]
        )
        orientations = np.array(
            [[pose.orientation.z, pose.orientation.w] for pose in msg.poses]
        )

        # Calculate Euler angles for orientations
        euler_angles = np.array(
            [
                quaternion_to_euler(orientation[0], orientation[1])
                for orientation in orientations
            ]
        )

        # Stack positions and Euler angles vertically to form eer_array
        self.eer_array = np.vstack((positions.T, euler_angles))

    def eer_particles_callback(self, msg):
        positions = np.array(
            [[pose.position.x, pose.position.y] for pose in msg.poses]
        )
        orientations = np.array(
            [[pose.orientation.z, pose.orientation.w] for pose in msg.poses]
        )
        self.eer_particles = np.zeros((3, len(msg.poses)))
        self.eer_particles[0:2, :] = positions.T
        self.eer_particles[2, :] = quaternion_to_euler(
            orientations[:, 0], orientations[:, 1]
        )

    def current_entropy_callback(self, msg):
        self.current_entropy = msg.point.x

    def dt_callback(self, msg):
        self.dt = msg.pose.position.x
        self.counter += self.dt

    def update_callback(self, msg):
        self.flag = msg.data

    def resample_callback(self, msg):
        self.resample = msg.data

    def eer_callback(self, msg):
        self.eer_points = np.zeros((3, len(msg.poses)))
        positions = np.array(
            [[pose.position.x, pose.position.y] for pose in msg.poses]
        )
        orientations = np.array(
            [[pose.orientation.z, pose.orientation.w] for pose in msg.poses]
        )

        self.eer_points[0:2, :] = positions.T
        self.eer_points[2, :] = quaternion_to_euler(
            orientations[:, 0], orientations[:, 1]
        )

    def w_eer_callback(self, msg):
        self.w_eer = msg.data

    def w_dist_callback(self, msg):
        self.w_dist = msg.data

    def cmd_vel_callback(self, msg):
        self.u = np.array([[msg.linear.x, rad2deg(msg.angular.z)]]).T
        self.angular = rad2deg(msg.angular.z)

    def map_plot(self):
        if self.robot_pose is None:
            return
        # Plotting Magnetic Map
        self.ax1.clear()
        self.ax1.set_title("Robot Pose")
        self.ax1.set_xlabel("X")
        self.ax1.set_ylabel("Y")
        self.ax1.grid()
        self.ax1.set_xlim(self.pf.map_x_dimensions)
        self.ax1.set_ylim(self.pf.map_y_dimensions)

        # self.ax1.contourf(x_2d, y_2d, mag_2d, 10, cmap="viridis")
        self.ax1.imshow(self.map_img, extent=[-3.0, 3.0, -1.75, 1.75])
        self.ax1.set_aspect(10 / 8)

        # Using weights to color particles between black (low weight) and red (high weight) and enlarge them based on weights
        self.ax1.scatter(
            self.pf_particles[0, :],
            self.pf_particles[1, :],
            s=1 + 500 * self.pf_weights,
            c=self.pf_weights,
            cmap="inferno",
            label="Particles",
        )

        # plotting robot Pose
        self.ax1.plot(
            self.robot_pose[0, 0],
            self.robot_pose[1, 0],
            "o",
            color="orange",
            label=f"Robot Pose = {self.robot_pose[0, 0]:.2f}, {self.robot_pose[1, 0]:.2f}",
        )
        self.ax1.plot(
            [
                self.robot_pose[0, 0],
                self.robot_pose[0, 0] + 0.25 * np.cos(self.robot_pose[2, 0]),
            ],
            [
                self.robot_pose[1, 0],
                self.robot_pose[1, 0] + 0.25 * np.sin(self.robot_pose[2, 0]),
            ],
            color="orange",
        )
        # Plotting path
        self.pose_plot = np.append(
            self.pose_plot, self.est_state[:2, 0].reshape((2, 1)), axis=1
        )
        self.ax1.plot(
            self.pose_plot[0, :],
            self.pose_plot[1, :],
            color="red",
            label="Robot Path",
        )

        # plotting estimated state
        self.ax1.plot(
            self.est_state[0, 0],
            self.est_state[1, 0],
            "x",
            color="r",
            label=f"Estimated State = {self.est_state[0, 0]:.2f}, {self.est_state[1, 0]:.2f}",
        )
        # Wrapping angle to [0, 2pi]

        self.ax1.plot(
            [
                self.est_state[0, 0],
                self.est_state[0, 0] + 0.25 * np.cos(self.est_state[2, 0]),
            ],
            [
                self.est_state[1, 0],
                self.est_state[1, 0] + 0.25 * np.sin(self.est_state[2, 0]),
            ],
            color="red",
        )

        # Plotting goal pose
        self.ax1.plot(
            self.goal_pose[0, 0],
            self.goal_pose[1, 0],
            "X",
            color="Red",
            label="Goal Pose",
        )
        # Plotting EER Particles
        scatter = self.ax1.scatter(
            self.eer_points[0, :],
            self.eer_points[1, :],
            s=1,
            color="blue",
            marker="x",
            label="EER Particles",
        )
        red_patch = mpatches.Patch(color="red", label=f"W_eer = {self.w_eer}")
        green_patch = mpatches.Patch(
            color="green", label=f"W_dist = {self.w_dist}"
        )

        # Get existing legend entries
        handles, labels = self.ax1.get_legend_handles_labels()

        # Add new legend entries
        handles.extend([red_patch, green_patch, scatter])
        labels.extend([f"W_eer = {self.w_eer}", f"W_dist = {self.w_dist}"])

        # Add the legend with all entries

        mean = self.est_state[:2, 0]
        cov = self.cov[:2, :2]
        self.add_covariance_ellipse(self.ax1, mean, cov, edgecolor="red")
        if self.flag and self.mag_img is not None:
            self.ax1.imshow(self.mag_img, extent=[2.0, 3.0, -1.75, -1.0])
            self.ax1.set_aspect(10 / 8)

        # self.ax1.legend(handles=handles, labels=labels, loc="lower left")
        self.data_plot()
        self.fig.canvas.flush_events()
        self.fig.canvas.draw()

    def add_covariance_ellipse(
        self, ax, mean, cov, n_std=3, facecolor="none", **kwargs
    ):
        """
        Add a covariance ellipse to the plot.

        Parameters:
        ax: matplotlib axes object
        mean: array-like, shape (2,) -- Mean of the distribution
        cov: array-like, shape (2, 2) -- Covariance matrix of the distribution
        n_std: float (default: 3) -- Number of standard deviations to determine the ellipse's radius
        facecolor: color (default: 'none') -- Fill color of the ellipse
        **kwargs: Keyword arguments for the Ellipse patch
        """
        vals, vecs = np.linalg.eigh(cov)
        x, y = vecs[:, 1]
        theta = np.degrees(np.arctan2(y, x))

        # Width and height of the ellipse are 2*n_std times the square root of the eigenvalues
        width, height = 2 * n_std * np.sqrt(vals)

        ellipse = patches.Ellipse(
            mean,
            height,
            width,
            theta,
            facecolor=facecolor,
            label=f"Covariance: x=  {self.cov[0, 0]:.2f}, y = {self.cov[1, 1]:.2f}",
            **kwargs,
        )

        self.ax1.add_patch(ellipse)

    def data_plot(self):
        # Plotting distance error between est_state and robot_pose
        self.distance_error = np.append(
            self.distance_error,
            np.linalg.norm(self.robot_pose[:2, 0] - self.est_state[:2, 0]),
        )

        self.time_data = np.append(self.time_data, self.counter)
        self.angular_array = np.append(self.angular_array, self.angular)
        self.entropy_data = np.append(self.entropy_data, self.current_entropy)
        self.ax2[0].clear()
        self.ax2[0].set_title("Distance Error")
        self.ax2[0].set_xlabel("Time")
        self.ax2[0].set_ylabel("Distance Error (m)")
        self.ax2[0].grid()
        self.ax2[0].plot(
            self.time_data,
            self.distance_error,
            "-",
            label="Error",
            color="orange",
        )
        self.ax2[0].legend(loc="upper left")

        # Plotting current entropy
        self.ax2[1].clear()
        self.ax2[1].set_title("Current Entropy")
        self.ax2[1].set_xlabel("Time")
        self.ax2[1].set_ylabel("Entropy [bits]")
        self.ax2[1].grid()
        self.ax2[1].plot(
            self.time_data,
            self.entropy_data,
            "-",
            label="Entropy",
            color="orange",
        )
        self.ax2[1].legend(loc="upper left")

        # Plotting control input

        # self.ax2[2].clear()
        # self.ax2[2].set_title("Control Input")
        # self.ax2[2].set_xlabel("Time")
        # self.ax2[2].set_ylabel("Control Input")
        # self.ax2[2].grid()
        # self.ax2[2].plot(
        #     self.time_data, self.angular_array, "-", label="Angular Velocity"
        # )
        # self.ax2[2].axhline(0, color="red", linestyle="dashdot")
        # self.ax2[2].axhline(self.angle_max, color="blue", linestyle="dashdot")
        # self.ax2[2].axhline(self.angle_min, color="blue", linestyle="dashdot")

        # Plotting covariance in x and y on separate plots
        self.cov_array_x = np.append(self.cov_array_x, self.cov[0, 0])
        self.cov_array_y = np.append(self.cov_array_y, self.cov[1, 1])
        self.det_cov_array = np.append(
            self.det_cov_array, np.linalg.det(self.cov)
        )
        self.ax2[2].clear()
        self.ax2[2].set_title("Covariance")
        self.ax2[2].set_xlabel("Time")
        self.ax2[2].set_ylabel("Covariance ($m^2$)")
        self.ax2[2].grid()
        self.ax2[2].plot(
            self.time_data, self.cov_array_x, "-", label="Covariance X"
        )
        self.ax2[2].plot(
            self.time_data, self.cov_array_y, "-", label="Covariance Y"
        )

        self.ax2_det.semilogy(
            self.time_data,
            self.det_cov_array,
            "-",
            color="r",
            linewidth=3,
            label="Determinant of Covariance",
        )

        self.ax2[2].legend(loc="upper left")

    def reset(self, event):
        print("Resetting")
        self.time_data = np.array([])
        self.cov_array_x = np.array([])
        self.cov_array_y = np.array([])
        self.det_cov_array = np.array([])
        self.distance_error = np.array([])
        self.entropy_data = np.array([])
        self.pose_plot = np.empty((2, 0))
        self.time_data = np.array([])
        self.counter = 0.0

        # Clear plots
        for ax in self.ax2:
            ax.clear()

        self.ax2_det.clear()  # Clear additional axis
        self.ax1.clear()  # Clear main plot axis

        # Redraw plots
        self.map_plot()  # Redraw the main plot

        self.fig.canvas.flush_events()
        self.fig.canvas.draw()

    def on_key_press(self, event: KeyEvent):
        if event.key == "r":
            self.reset(event)


def main(args=None):
    rclpy.init(args=args)
    node_template = MagNavViz()
    try:
        rclpy.spin(node_template)
    except KeyboardInterrupt:
        node_template.get_logger().warn("Keyboard Interrupt")

    finally:
        node_template.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
