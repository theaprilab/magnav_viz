import math
import numpy as np
import scipy.stats as stats
from scipy import interpolate


def deg2rad(x):
    """This function converts degrees to radians"""
    return x * np.pi / 180


def rad2deg(rad):
    return rad * 180.0 / np.pi


class ParticleFilter:
    """Particle Filter class for localization. This class implements the particle filter algorithm for localization in an magnetic anomaly map.

    It has all the steps housed in functions, and calculates it's own likelihood. The resample methods available are SIR, Stratified, Systematic
    and Gausssian around estimated pose. The default motion model used here is a simple unicycle model. The map given is also interpolated to a
    finer grid as a magnetic map is able to be interpolated. The magnetic map is given as a csv file with columns x, y, A, mag, phi. There are functions
    present to convert a pose to a magnetic measurement and vice versa."""

    def __init__(
        self,
        data_file,
        num_particles=1000,
        Q=np.diag([0.001, 0.001, deg2rad(0.5)]) ** 2,
        R=np.diag([100]) ** 2,
        state_shape=(3, 1),
        dt=0.01,
        intp=False,
    ):
        """Initialize particle filter

        Parameters:
            num_particles -> number of particles
            Q -> process noise covariance matrix
            R -> measurement noise covariance matrix
            dt -> time step
            control_input -> control input vector
        Returns: None
        """
        self.num_particles = num_particles
        self.particles = np.zeros((state_shape[0], num_particles))
        self.weights = np.zeros((1, num_particles)) + (1 / num_particles)
        self.weights /= np.sum(self.weights)
        self.state = np.zeros(state_shape)
        self.Q = Q
        self.R = R
        self.dt = dt

        map_data = np.genfromtxt(data_file, delimiter=",", skip_header=1)
        self.map = self.map_builder(map_data, intp=intp)
        self.map_x_dimensions = (np.min(self.map[:, 0]), np.max(self.map[:, 0]))
        self.map_y_dimensions = (np.min(self.map[:, 1]), np.max(self.map[:, 1]))

    def map_builder(self, map_data, entire_map=False, intp=False):
        """Build the magnetic map from the given data

        Parameters:
            map_data -> Data from the magnetic map
            entire_map -> Boolean to return the entire map or not (includes A and phi)
            intp -> Boolean to interpolate the map or not
        Returns:
            map -> magnetic map
        """
        x = map_data[:, 0]
        y = map_data[:, 1]
        A = map_data[:, 2]
        mag = map_data[:, 3]
        # phi = map_data[:, 4]
        mag_map = np.hstack(
            (
                np.array([x]).T,
                np.array([y]).T,
                np.array([A]).T,
                np.array([mag]).T,
                np.array([phi]).T,
            )
            if entire_map
            else (np.array([x]).T, np.array([y]).T, np.array([mag]).T)
        )
        # Interpolating the magnetic map to a finer grid using scipy
        if intp:
            if entire_map:
                x = np.linspace(np.min(x), np.max(x), 100)
                y = np.linspace(np.min(y), np.max(y), 100)
                x, y = np.meshgrid(x, y)
                mag_map = interpolate.griddata(
                    (map_data[:, 0], map_data[:, 1]),
                    map_data[:, 2],
                    (x, y),
                    method="cubic",
                )
            else:
                new_x = np.arange(np.min(x), np.max(x), 0.1)
                new_y = np.arange(np.min(y), np.max(y), 0.1)
                new_X, new_Y = np.meshgrid(new_x, new_y)
                mag_values = interpolate.griddata(
                    (x, y),
                    mag.ravel(),
                    (new_X, new_Y),
                    method="linear",
                )
                mag_map = np.hstack(
                    (
                        new_X.reshape(-1, 1),
                        new_Y.reshape(-1, 1),
                        mag_values.reshape(-1, 1),
                    )
                )

        return mag_map

    def motion_model(
        self, x, u, dt, Q, add_noise=True, state_model=np.diag([1, 1, 1])
    ) -> np.ndarray:
        """Motion model for the particle filter

        Parameters:
            x -> state vector
            u -> control input vector
            dt -> time step
            Q -> process noise covariance matrix
            add_noise -> boolean to add noise or not
            state_model -> state model matrix
        Returns:
            x -> state vector after motion
        """

        u_noisy = (
            np.random.multivariate_normal(x * 0.0, Q * dt)
            if add_noise
            else np.zeros((3, 1))
        )
        u_noisy[2] = (u_noisy[2]) % (2 * np.pi)

        control_model = np.array(
            [[dt * math.cos(x[2]), 0], [dt * math.sin(x[2]), 0], [0, dt]]
        )
        x = x.reshape(x.shape[0], 1)
        x = state_model @ x + ((control_model @ u) + u_noisy.reshape(3, 1))
        # Wrapping Angle between 0 and 2pi
        x[2] = (x[2]) % (2 * np.pi)
        # Reshaping for multivariate normal to N vector
        x = x.reshape(x.shape[0])
        # Adding multivariate gaussian noise to the motion model using process covariance

        return x

    def mag_measurement_model(
        self, state, R, query_map=np.array([[]]), add_noise=True
    ) -> np.ndarray:
        """Measurement model for the particle filter

        Parameters:
            state -> state vector
            R -> measurement noise covariance matrix
            add_noise -> boolean to add noise or not
        Returns:
            z -> measurement vector
        """
        query_map = self.map if query_map.shape[1] == 0 else query_map
        state = state.reshape(state.shape[0], -1)

        # Find the closest value to the state
        map_x = query_map[:, 0]
        map_y = query_map[:, 1]
        map_mag = query_map[:, 2]

        # Calculate distances from each state to each point in the map
        distances = np.sqrt(
            (map_x[:, None] - state[0, :]) ** 2 + (map_y[:, None] - state[1, :]) ** 2
        )

        # Find the closest row for each state
        closest_rows = np.argmin(distances, axis=0)

        # Get the magnitude for the closest row for each state
        mags = map_mag[closest_rows]

        # Add noise if required
        if add_noise:
            mags += np.random.normal(0.0, np.sqrt(R[0, 0]), size=mags.shape)

        return np.array([mags])

    def pose_from_mag(self, z) -> np.ndarray:
        """Finding the pose from the magnetic measurement

        Parameters:
            z -> measurement vector
        Returns:
            pose_vec -> state vector of the sensor measurement
        """
        pose_vec = np.empty((0, 2))

        for ii in range(z.shape[1]):
            # Using z find the closest x,y in the map
            mag = z[0, ii]
            map_x = self.map[:, 0]
            map_y = self.map[:, 1]
            map_mag = self.map[:, 2]
            distances = np.abs(map_mag - mag)
            # Get the indices of the n closest measurements
            closest_rows = np.argmin(distances)
            # Average the x coordinates of the n closest measurements
            x = np.mean(map_x[closest_rows])
            # Average the y coordinates of the n closest measurements
            y = np.mean(map_y[closest_rows])
            pose_vec = np.append(pose_vec, np.array([[x, y]]), axis=0)
        return pose_vec.T

    def initialize_particles(
        self,
        particles,
        angle_range=(0, 2 * np.pi),
        map_x_dimensions=(-2.5, 2.5),
        map_y_dimensions=(-4.5, 4.5),
        gaussian=False,
        robot_pose=np.array([[0, 0, 0]]).T,
        Q=None,
    ):
        """Randomly initialize particles in the given range, assigning to self.particles

        Parameters:
            x_range -> tuple of (min,max) x values (Usually from a map)
            y_range -> tuple of (min,max) y values (Usually from a map)
        Returns:
            None
        """
        if Q is None:
            Q = self.Q

        self.particles[0, :] = np.random.uniform(
            map_x_dimensions[0], map_x_dimensions[1], size=self.num_particles
        )
        self.particles[1, :] = np.random.uniform(
            map_y_dimensions[0], map_y_dimensions[1], size=self.num_particles
        )
        self.particles[2, :] = np.random.uniform(
            angle_range[0], angle_range[1], size=self.num_particles
        )
        if gaussian:
            self.particles = np.random.multivariate_normal(
                robot_pose.reshape(3), Q, size=self.num_particles
            ).T
        return None

    def predict(
        self,
        particles,
        u,
        dt,
        Q,
        clip=True,
        add_noise=True,
    ) -> np.ndarray:
        """The predict step will take the particles and predict them using the control input.
        Since the control input will cause imperfect motion, we will add noise to the particles
        using the process noise covariance matrix Q.

        Parameters:
            u -> control input vector
            dt -> time step
        Returns:
            particles -> particles after prediction step
        """
        particles = particles.copy()  # Copying to avoid changing the original particles
        if add_noise:
            particles += np.random.multivariate_normal(
                np.zeros(3), Q * dt, size=particles.shape[1]
            ).T
        sines = np.sin(particles[2, :])
        cosines = np.cos(particles[2, :])
        local_deltas = np.zeros((3, particles.shape[1]))
        local_deltas[0, :] = u[0] * cosines * dt
        local_deltas[1, :] = u[0] * sines * dt
        local_deltas[2, :] = u[1] * dt
        particles += local_deltas
        particles[2, :] = (particles[2, :]) % (2 * np.pi)
        # for ii in np.arange(particles.shape[1]):
        #     particles[:, ii] = self.motion_model(
        #         x=particles[:, ii], u=u, dt=dt, Q=Q, add_noise=add_noise
        #     )
        # Clipping to map size since there is a magnetic map, Not necessary for free space
        particles[:2, :] = (
            np.clip(
                particles[:2, :],
                np.array([[self.map_x_dimensions[0]], [self.map_y_dimensions[0]]]),
                np.array(
                    [
                        [self.map_x_dimensions[1]],
                        [self.map_y_dimensions[1]],
                    ]
                ),
            )
            if clip
            else particles[:2, :]
        )
        return particles

    @staticmethod
    def likelihood(Z, z_k, R):
        """
        Calculate the likelihood of the measurement assuming a multivariate Gaussian distribution.

        Parameters:
            z -> Measurement vector (observation)
            z_k -> Measurement at the current time step (predicted observation)
            R -> Measurement noise covariance matrix

        Returns:
            likelihood -> Likelihood of the measurement
        """
        # Calculate the difference between the actual measurement and predicted measurement
        residuals = z_k - Z
        # Calculate the likelihood using the multivariate Gaussian probability density function
        likelihood = np.exp(
            -0.5 * np.dot(residuals.T, np.dot(np.linalg.inv(R), residuals))
        )
        return likelihood

    def update(self, weights, z, z_k, R) -> np.ndarray:
        """The update step will update the weights of the particles based on the measurement z by calculating a likelihood.

        Parameters:
            particles -> particles after prediction step
            weights -> weights after prediction step
            z -> measurement vector
            z_k -> measurement at current time step
            R -> measurement noise covariance matrix
        Returns:
            weights -> weights after update step
        """
        weights = weights.copy()
        # Calculating the weights using the measurement model
        # for ii in range(weights.shape[1]):
        #     weights[0, ii] *= self.likelihood(Z=z[0, ii], z_k=z_k, R=R)
        weights *= stats.multivariate_normal.pdf(z.flatten(), mean=z_k, cov=R)
        # Normalizing the weights
        weights += 1.0e-15  # avoid round-off to zero
        weights /= np.sum(weights)
        return weights

    @staticmethod
    def estimate(particles, weights):
        """Estimate the state using the particles and weights
        Parameters:
            particles -> particles that represent the state
            weights -> weights that represent the confidence in the particles
        Returns:
            estimate -> estimated state
            cov -> covariance of the estimated state
        """
        pos = particles[:, :]
        estimate = np.average(
            pos, weights=np.vstack([weights, weights, weights]), axis=1
        ).T
        yaw_mean = np.arctan2(
            np.sum(np.sin(pos[2, :]) * weights),
            np.sum(np.cos(pos[2, :]) * weights),
        )
        estimate[2] = yaw_mean
        # Wrapping angle between 0 and 2pi
        estimate[2] = (estimate[2]) % (2 * np.pi)
        # Estimating covariance
        cov = np.cov(pos, aweights=weights.flatten(), ddof=0)
        return estimate.reshape((3, 1)), cov

    @staticmethod
    def resample(particles, weights):
        """Resample the particles and weights using SIR

        Parameters:
            particles -> particles after update step
            weights -> weights after update step
        Returns:
            particles -> resampled particles
            weights -> resampled weights
        """
        N = particles.shape[1]
        rng = np.random.default_rng()  # Using default random number generator
        indexes = rng.choice(a=np.arange(N), size=N, p=weights.flatten())
        # resample according to indexes
        particles = particles[:, indexes]
        weights = weights[:, indexes]
        weights /= np.sum(weights)
        # Roughening
        particles += np.random.normal(0, 0.5, size=particles.shape)
        return particles, weights

    def resample_gaussian(self, particles, weights, x_k, M=5):
        """Resample the particles and weights, with the particles being gaussian distributed around potential sensor measurements z

        Parameters:
            particles -> particles after update step
            weights -> weights after update step
            x_k -> robot pose at step k
        Returns:
            particles -> resampled particles
            weights -> resampled weights
        """
        N = particles.shape[1]
        z_vec = np.empty((0, 1))
        for ii in range(M):
            z = self.mag_measurement_model(x_k, self.R, add_noise=True)
            z_vec = np.append(z_vec, z)
        z_vec = z_vec.reshape(1, -1)
        x_k = self.pose_from_mag(z_vec)
        # Taking every 1/Mth of the particles and resampling them around each measurement pose
        Nth = int(N / M)
        for ii in range(M):
            particles[:2, ii * Nth : (ii + 1) * Nth] = np.random.multivariate_normal(
                x_k[:, ii], self.Q[:2, :2] * 2, size=Nth
            ).T
        weights = np.zeros((1, N)) + (1 / N)
        weights /= np.sum(weights)
        return particles, weights

    @staticmethod
    def resample_stratified(particles, weights):
        """
        Resample the particles and weights using stratified resampling.

        Parameters:
            particles -> Particle states after the update step.
            weights -> Weights corresponding to the particles after the update step.

        Returns:
            particles -> Resampled particles.
            weights -> Resampled weights.
        """
        N = particles.shape[1]

        # Calculate cumulative weights for stratification
        cum_weights = np.cumsum(weights)

        # Generate random numbers for each stratum
        u_samples = (np.arange(N) + np.random.random(N)) / N

        # Resampling
        indexes = np.zeros(N, dtype=int)
        j = 0
        for i in range(N):
            while u_samples[i] > cum_weights[j]:
                j += 1
            indexes[i] = j

        # Resampled particles and weights
        particles = particles[:, indexes]
        weights = (
            np.ones(N) / N
        )  # Reset weights to uniform distribution after resampling

        # Roughening (optional)
        particles += np.random.normal(0, 0.015, size=particles.shape)

        return particles, weights.reshape(1, -1)

    @staticmethod
    def resample_systematic(particles, weights):
        """
        Resample the particles and weights using systematic resampling

        Parameters:
            particles -> Particle states after the update step
            weights -> Weights corresponding to the particles after the update step

        Returns:
            particles -> Resampled particles
            weights -> Resampled weights
        """
        N = particles.shape[1]
        rng = np.random.default_rng()

        # Creating the strata
        strata = (np.arange(N) + rng.uniform(0, 1)) / N

        # Resampling
        indexes = np.zeros(N, dtype=int)
        cum_weights = np.cumsum(weights)
        i, j = 0, 0
        while i < N:
            if strata[i] < cum_weights[j]:
                indexes[i] = j
                i += 1
            else:
                j += 1

        particles = particles[:, indexes]
        weights = (
            np.ones(N) / N
        )  # Reset weights to uniform distribution after resampling

        # Roughening (optional)
        particles += np.random.normal(0, 0.015, size=particles.shape)

        return particles, weights.reshape(1, -1)

    @staticmethod
    def neff(weights):
        """Calculate the effective number of particles
        Parameters:
            weights -> weights after update step
        Returns:
            neff -> effective number of particles
        """
        return 1 / np.sum(weights**2)
