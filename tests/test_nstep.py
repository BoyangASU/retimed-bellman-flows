import unittest

import numpy as np

from utils.nstep import compute_nstep_fields


class NStepFieldsTest(unittest.TestCase):
    def test_stops_at_absorbing_transition(self):
        out = compute_nstep_fields(
            rewards=np.array([1.0, 2.0, 3.0, 4.0]),
            masks=np.array([1.0, 0.0, 1.0, 0.0]),
            terminals=np.array([0.0, 1.0, 0.0, 1.0]),
            idxs=np.array([0, 2]),
            n_step=3,
            discount=0.5,
        )
        np.testing.assert_allclose(out['rewards'], [2.0, 5.0])
        np.testing.assert_allclose(out['discounts'], [0.0, 0.0])
        np.testing.assert_array_equal(out['last_idxs'], [1, 3])
        np.testing.assert_array_equal(out['steps'], [2, 2])

    def test_timeout_boundary_can_bootstrap(self):
        out = compute_nstep_fields(
            rewards=np.array([1.0, 2.0, 100.0]),
            masks=np.ones(3),
            terminals=np.array([0.0, 1.0, 1.0]),
            idxs=np.array([0]),
            n_step=3,
            discount=0.5,
        )
        np.testing.assert_allclose(out['rewards'], [2.0])
        np.testing.assert_allclose(out['discounts'], [0.25])
        np.testing.assert_array_equal(out['last_idxs'], [1])

    def test_one_step_is_original_transition(self):
        rewards = np.array([0.25, -1.0], dtype=np.float32)
        masks = np.array([1.0, 0.0], dtype=np.float32)
        terminals = np.array([0.0, 1.0], dtype=np.float32)
        out = compute_nstep_fields(rewards, masks, terminals, [0, 1], 1, 0.9)
        np.testing.assert_allclose(out['rewards'], rewards)
        np.testing.assert_allclose(out['discounts'], [0.9, 0.0])
        np.testing.assert_array_equal(out['last_idxs'], [0, 1])

    def test_precomputed_boundaries_match_fallback(self):
        rewards = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
        masks = np.array([1.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float32)
        terminals = np.array([0.0, 0.0, 1.0, 0.0, 1.0], dtype=np.float32)
        idxs = np.arange(len(rewards))
        boundaries = np.flatnonzero((terminals > 0) | (masks <= 0))

        fallback = compute_nstep_fields(
            rewards, masks, terminals, idxs, n_step=4, discount=0.9)
        precomputed = compute_nstep_fields(
            rewards,
            masks,
            terminals,
            idxs,
            n_step=4,
            discount=0.9,
            boundary_locs=boundaries,
        )
        for key in fallback:
            np.testing.assert_array_equal(precomputed[key], fallback[key])


if __name__ == '__main__':
    unittest.main()
