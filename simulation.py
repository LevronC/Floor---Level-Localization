import random

from hmm_model import HMM, truncated_normal_logpdf
from gps_dropout import generate_dropout_flags
from sim_config import (
    GPS_BOUNDS,
    GPS_MEAN_INDOOR,
    GPS_MEAN_ROOF,
    PRESSURE_BOUNDS,
    PRESSURE_DROP_PER_FLOOR_HPA,
    SEA_LEVEL_PRESSURE_HPA,
    TURNS_BOUNDS,
    TURNS_MEAN_INDOOR,
    TURNS_MEAN_ROOF,
    get_noise_sigmas,
)


def sample_truncated_normal(mu, sigma, a, b):
    """Generates a sample from a truncated normal distribution using rejection sampling."""
    while True:
        x = random.gauss(mu, sigma)
        if a <= x <= b:
            return x


class GarageSimulator:
    def __init__(self, num_floors=5, pi=None, A=None, floor_params=None):
        """
        Initializes the garage simulation environment.

        Parameters:
        - num_floors (int): Number of floors F
        - pi (list): Initial probability distribution over floors (1-indexed). Defaults to entering on floor 1.
        - A (list of lists): Transition matrix. Defaults to a standard banded matrix.
        - floor_params (dict): Sensor emission parameters for each floor.
        """
        self.num_floors = num_floors

        if pi is None:
            self.pi = [0.0] * num_floors
            self.pi[0] = 0.9
            if num_floors > 1:
                self.pi[1] = 0.1
        else:
            self.pi = pi

        if A is None:
            self.A = [[0.0] * num_floors for _ in range(num_floors)]
            for i in range(num_floors):
                if num_floors == 1:
                    self.A[i][i] = 1.0
                elif i == 0:
                    self.A[i][i] = 0.8
                    self.A[i][i + 1] = 0.2
                elif i == num_floors - 1:
                    self.A[i][i - 1] = 0.2
                    self.A[i][i] = 0.8
                else:
                    self.A[i][i - 1] = 0.1
                    self.A[i][i] = 0.7
                    self.A[i][i + 1] = 0.2
        else:
            self.A = A

        if floor_params is None:
            self.floor_params = {}
            for j in range(1, num_floors + 1):
                self.floor_params[j] = {
                    "pressure_mean": SEA_LEVEL_PRESSURE_HPA
                    - PRESSURE_DROP_PER_FLOOR_HPA * (j - 1),
                    "gps_mean": GPS_MEAN_ROOF if j == num_floors else GPS_MEAN_INDOOR,
                    "turns_mean": TURNS_MEAN_ROOF if j == num_floors else TURNS_MEAN_INDOOR,
                }
        else:
            self.floor_params = floor_params

    def generate_trip(
        self,
        T,
        gps_dropout_prob=0.2,
        noise_level="medium",
        gps_dropout_duration=1,
    ):
        """
        Generates a ground truth path of length T and a corresponding noisy multi-channel observation sequence.

        Returns:
        - true_path (list of int): List of ground truth floors (1-indexed)
        - observations (list of tuples): List of (pressure, gps, turns, is_dropout) readings
        """
        sigma_P, sigma_G, sigma_C = get_noise_sigmas(noise_level)
        dropout_flags = generate_dropout_flags(T, gps_dropout_prob, gps_dropout_duration)

        true_path = []
        curr_floor = random.choices(range(1, self.num_floors + 1), weights=self.pi)[0]
        true_path.append(curr_floor)

        for _ in range(2, T + 1):
            transitions = self.A[curr_floor - 1]
            curr_floor = random.choices(range(1, self.num_floors + 1), weights=transitions)[0]
            true_path.append(curr_floor)

        p_lo, p_hi = PRESSURE_BOUNDS
        g_lo, g_hi = GPS_BOUNDS
        c_lo, c_hi = TURNS_BOUNDS

        observations = []
        for t, curr_floor in enumerate(true_path):
            params = self.floor_params[curr_floor]
            P = sample_truncated_normal(params["pressure_mean"], sigma_P, p_lo, p_hi)

            is_dropout = dropout_flags[t]
            if is_dropout:
                G = 0.0
            else:
                G = sample_truncated_normal(params["gps_mean"], sigma_G, g_lo, g_hi)

            C = sample_truncated_normal(params["turns_mean"], sigma_C, c_lo, c_hi)
            observations.append((P, G, C, is_dropout))

        return true_path, observations

    def create_hmm_model(self, noise_level="medium"):
        """Creates an HMM instance representing the simulated environment."""
        sigma_P, sigma_G, sigma_C = get_noise_sigmas(noise_level)
        p_lo, p_hi = PRESSURE_BOUNDS
        g_lo, g_hi = GPS_BOUNDS
        c_lo, c_hi = TURNS_BOUNDS

        def continuous_log_emission_fn(state, obs):
            # log b_j(o) = log p(P|j) + log p(G|j) + log p(C|j), computed in log space so a
            # reading far from every floor mean (|z| > ~38) stays finite instead of underflowing
            p_val, g_val, c_val, is_dropout = obs
            params = self.floor_params[state]

            p_log = truncated_normal_logpdf(p_val, params["pressure_mean"], sigma_P, p_lo, p_hi)

            if is_dropout or g_val == 0.0:
                g_log = 0.0  # GPS missing: uninformative, likelihood 1
            else:
                g_log = truncated_normal_logpdf(g_val, params["gps_mean"], sigma_G, g_lo, g_hi)

            c_log = truncated_normal_logpdf(c_val, params["turns_mean"], sigma_C, c_lo, c_hi)
            return p_log + g_log + c_log

        return HMM(self.num_floors, self.pi, self.A, log_emission_fn=continuous_log_emission_fn)


def is_sequence_physically_valid(path):
    """Checks if the floor sequence contains only valid adjacent transitions (difference <= 1)."""
    if len(path) <= 1:
        return True
    for t in range(1, len(path)):
        if abs(path[t] - path[t - 1]) > 1:
            return False
    return True


def calculate_metrics(true_path, predicted_path):
    """Computes the per-timestep accuracy and checks exact sequence matches and physical validity."""
    T = len(true_path)
    correct_steps = sum(1 for t in range(T) if true_path[t] == predicted_path[t])
    timestep_acc = correct_steps / T
    exact_match = 1.0 if true_path == predicted_path else 0.0
    validity = 1.0 if is_sequence_physically_valid(predicted_path) else 0.0
    return timestep_acc, exact_match, validity
