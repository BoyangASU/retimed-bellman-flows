import unittest

import numpy as np


class ReBFTargetAlgebraTest(unittest.TestCase):
    def test_same_time_shared_matches_pcbf_lambda_transform(self):
        rng = np.random.default_rng(7)
        batch_size = 128
        reward = rng.normal(size=(batch_size, 1))
        endpoint = rng.normal(size=(batch_size, 1))
        eps = rng.normal(size=(batch_size, 1))
        successor_velocity = rng.normal(size=(batch_size, 1))
        done = rng.integers(0, 2, size=(batch_size, 1)).astype(np.float64)
        gamma = 0.97
        kappa = 0.4
        gamma_mask = gamma * (1.0 - done)

        base = reward + gamma_mask * endpoint - eps
        control = endpoint - eps
        rebf_family = base + kappa * gamma_mask * (successor_velocity - control)

        lam = kappa * gamma
        lambda_mask = lam * (1.0 - done)
        pcbf = (
            reward
            + lambda_mask * successor_velocity
            + (gamma_mask - lambda_mask) * endpoint
            + (lam - 1.0) * eps
            - done * lam * eps
        )
        np.testing.assert_allclose(rebf_family, pcbf, atol=1e-12, rtol=1e-12)

    def test_retimed_formula_matches_interpolated_form(self):
        rng = np.random.default_rng(11)
        reward = rng.normal(size=(256, 1))
        endpoint = rng.normal(size=(256, 1))
        eps = rng.normal(size=(256, 1))
        successor_velocity = rng.normal(size=(256, 1))
        t = rng.uniform(0.0, 1.0, size=(256, 1))
        gamma_n = rng.uniform(0.0, 0.999, size=(256, 1))
        kappa = 0.63

        z_t = (1.0 - t) * eps + t * (reward + gamma_n * endpoint)
        alpha = 1.0 - (1.0 - gamma_n) * t
        xi = (z_t - t * reward) / alpha
        control = endpoint - eps
        base = reward + gamma_n * endpoint - eps

        correction_form = base + kappa * gamma_n / alpha * (successor_velocity - control)
        interpolated_form = (
            reward
            - (1.0 - gamma_n) * xi
            + gamma_n / alpha * ((1.0 - kappa) * control + kappa * successor_velocity)
        )
        np.testing.assert_allclose(correction_form, interpolated_form, atol=1e-11, rtol=1e-11)

    def test_rho_constructs_requested_correlation(self):
        rng = np.random.default_rng(19)
        eps_path = rng.normal(size=200_000)
        eps_aux = rng.normal(size=200_000)
        rho = 0.65
        eps_succ = rho * eps_path + np.sqrt(1.0 - rho**2) * eps_aux
        empirical = np.corrcoef(eps_path, eps_succ)[0, 1]
        self.assertAlmostEqual(empirical, rho, delta=0.01)


if __name__ == '__main__':
    unittest.main()
