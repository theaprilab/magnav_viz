import math
import numpy as np
import scipy.stats as stats
from .ParticleFilter import *


class ParticleEER:
    """Calculates the Expected Entropy Reduction using a Particles"""

    def __init__(self, num_particles, R, dt, data_file):
        """Initialize the Particle EER class"""
        self.pf = ParticleFilter(num_particles=num_particles, R=R, data_file=data_file)
        self.dt = dt

    def entropy(
        self, z_k, z, particles, weights, prev_particles, prev_weights, is_update=False
    ):
        """Calculate the entropy of a probability distribution using the particle filter entropy method
        formulated by Boers et al. in Particle Filter Based Entropy"""
        z_k = np.copy(z_k)
        z = np.copy(z)
        particles = np.copy(particles)
        weights = np.copy(weights)
        prev_particles = np.copy(prev_particles)
        prev_weights = np.copy(prev_weights)

        # Calculating the measurement likelihood
        measurement_likelihood = np.zeros(z.shape[-1])
        for ii in range(z.shape[-1]):
            measurement_likelihood[ii] = self.likelihood(
                z=z.flatten()[ii], z_k=z_k.flatten(), R=self.pf.R
            )

        particles_likelihood = np.zeros(particles.shape[1])

        # Calculate the likelihood of each particle
        for ii in range(particles.shape[1]):
            particle_likelihood = stats.multivariate_normal.pdf(
                x=prev_particles[:2, :].T,
                mean=particles[:2, ii].T,
                cov=self.pf.Q[:2, :2],
            )
            particles_likelihood[ii] = np.nansum(
                particle_likelihood.reshape(1, -1) * prev_weights
            )

        first_term_product = (
            measurement_likelihood * prev_weights
        )  # log [ sum(p(z_k | x_k) * w_k-1)]
        first_term = np.log2(
            np.nansum(first_term_product[np.isfinite(first_term_product)])
        )
        second_term_product = (
            np.log2((measurement_likelihood * particles_likelihood)) * weights
        )  # sum(log(p(z_k | x_k) * sum(p(x_k | x_k-1)(w_k-1))) * w_k)

        second_term = np.nansum(second_term_product[np.isfinite(second_term_product)])
        third_term = -np.nansum(
            np.log2(particles_likelihood) * weights
        )  # -sum(log(sum(p(x_k | x_k-1)(w_k-1))) * w_k)

        entropy = first_term - second_term if is_update else third_term  # H(p(x_k|z_k))

        return entropy

    def expected_entropy_reduction(
        self,
        particles,
        weights,
        future_particles,
        current_entropy,
        interval,
    ):
        """Calculate the expected entropy reduction using a future set of particles that have been sampled from the
        prior belief and predicted using the motion model."""
        particles = np.copy(particles)
        weights = np.copy(weights)
        future_particles = np.copy(future_particles)
        current_entropy = np.copy(current_entropy)

        # w_k+1
        future_weights = np.zeros((1, particles.shape[1]))
        future_measurement_likelihood = np.zeros(particles.shape[1])

        # z_k+1
        measurement_future_particles = self.pf.mag_measurement_model(
            future_particles, np.array([[100]]) ** 2, add_noise=False
        )
        future_measurement_likelihood = np.zeros(measurement_future_particles.shape[1])

        for ii in range(measurement_future_particles.shape[1]):
            future_measurement_likelihood[ii] = self.likelihood(
                z_k=self.pf.mag_measurement_model(
                    future_particles[:, ii], self.pf.R, add_noise=True
                ),
                z=measurement_future_particles[:, ii],
                R=self.pf.R,
            )  # bel(z_k+1 | x_k+1)

        future_weights = (future_measurement_likelihood * weights).flatten()
        future_weights /= np.sum(future_weights)
        Hp_k = np.zeros(future_particles.shape[1])
        EER = np.zeros(future_particles.shape[1])
        for jj in range(future_particles.shape[1]):
            Hp_k[jj] = self.entropy(
                z_k=self.pf.mag_measurement_model(
                    future_particles[:, jj], self.pf.R, add_noise=True
                ),
                z=measurement_future_particles[
                    :,
                    (int(np.floor(jj / interval)))
                    * interval : (int(np.ceil((jj + 1) / interval)) * interval),
                ].reshape(1, -1),
                particles=future_particles[
                    :,
                    (int(np.floor(jj / interval)))
                    * interval : (int(np.ceil((jj + 1) / interval)) * interval),
                ].reshape(3, -1),
                weights=future_weights[
                    (int(np.floor(jj / interval)))
                    * interval : (int(np.ceil((jj + 1) / interval)) * interval),
                ].reshape(1, -1),
                prev_particles=particles[
                    :,
                    (int(np.floor(jj / interval)))
                    * interval : (int(np.ceil((jj + 1) / interval)) * interval),
                ].reshape(3, -1),
                prev_weights=weights[
                    :,
                    (int(np.floor(jj / interval)))
                    * interval : (int(np.ceil((jj + 1) / interval)) * interval),
                ].reshape(1, -1),
                is_update=True,
            )

            EER[jj] = current_entropy - (Hp_k[jj] * future_measurement_likelihood[jj])
        return EER, future_particles, future_weights

    @staticmethod
    def likelihood(z, z_k, R):
        """
        Calculate the likelihood of the measurement assuming a multivariate Gaussian distribution.

        Inputs:
            z (numpy.ndarray): Measurement vector (observation)
            z_k (numpy.ndarray): Measurement at the current time step (predicted observation)
            R (numpy.ndarray): Measurement noise covariance matrix

        Outputs:
            likelihood (float): Likelihood of the measurement
        """
        # Calculate the difference between the actual measurement and predicted measurement
        residual = z_k - z

        # Compute the Mahalanobis distance squared
        mahalanobis_sq = np.dot(residual.T, np.dot(np.linalg.inv(R), residual))

        # Calculate the likelihood using the multivariate Gaussian probability density function
        likelihood = np.exp(-0.5 * mahalanobis_sq) / np.sqrt(
            np.linalg.det(2 * np.pi * R)
        )

        return likelihood
