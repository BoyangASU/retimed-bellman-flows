"""Pure NumPy helpers for constructing episode-safe n-step transitions."""

from __future__ import annotations

import numpy as np


def compute_nstep_fields(
    rewards,
    masks,
    terminals,
    idxs,
    n_step,
    discount,
    boundary_locs=None,
):
    """Aggregate rewards and bootstrap discounts without crossing episodes.

    Args:
        rewards: Per-transition rewards with shape ``[N]``.
        masks: Per-transition bootstrap masks with shape ``[N]``.
        terminals: Episode-boundary indicators with shape ``[N]``.
        idxs: Starting transition indices with shape ``[B]``.
        n_step: Maximum number of transitions to aggregate.
        discount: Scalar one-step discount.
        boundary_locs: Optional sorted indices at which a trajectory or
            bootstrap segment ends.  Supplying the precomputed array avoids
            scanning the full dataset for every sampled minibatch.

    Returns:
        Dictionary containing ``rewards``, ``masks``, ``discounts``,
        ``terminals``, ``last_idxs``, and ``steps``.  ``discounts`` already
        includes both ``discount ** steps`` and the product of bootstrap masks.

    A zero bootstrap mask is treated as a boundary even if ``terminals`` is
    malformed.  Dataset exhaustion is also a boundary.  Time-limit boundaries
    with mask one remain bootstrap-able from their final ``next_observation``.
    """
    rewards = np.asarray(rewards)
    masks = np.asarray(masks)
    terminals = np.asarray(terminals)
    idxs = np.asarray(idxs, dtype=np.int64)

    if rewards.ndim != 1 or masks.ndim != 1 or terminals.ndim != 1:
        raise ValueError("rewards, masks, and terminals must be rank-one arrays")
    if not (len(rewards) == len(masks) == len(terminals)):
        raise ValueError("rewards, masks, and terminals must have equal length")
    if len(rewards) == 0:
        raise ValueError("cannot build n-step transitions from an empty dataset")
    if int(n_step) != n_step or n_step < 1:
        raise ValueError(f"n_step must be a positive integer, got {n_step!r}")
    if not 0.0 <= float(discount) <= 1.0:
        raise ValueError(f"discount must lie in [0, 1], got {discount!r}")
    if np.any(idxs < 0) or np.any(idxs >= len(rewards)):
        raise IndexError("n-step start index is outside the dataset")

    n_step = int(n_step)
    discount = float(discount)
    # Stop on an episode boundary, on a non-bootstrap transition, or at EOF.
    # Dataset.sample supplies this array from a one-time preprocessing pass;
    # retain the optional fallback so this pure helper stays easy to test and
    # use independently.
    if boundary_locs is None:
        boundary_locs = np.flatnonzero((terminals > 0) | (masks <= 0))
        if len(boundary_locs) == 0 or boundary_locs[-1] != len(rewards) - 1:
            boundary_locs = np.concatenate([boundary_locs, [len(rewards) - 1]])
        boundary_locs = np.unique(boundary_locs)
    else:
        boundary_locs = np.asarray(boundary_locs, dtype=np.int64)
        if boundary_locs.ndim != 1 or len(boundary_locs) == 0:
            raise ValueError("boundary_locs must be a nonempty rank-one array")
        if boundary_locs[0] < 0 or boundary_locs[-1] != len(rewards) - 1:
            raise ValueError("boundary_locs must end at the final dataset index")
        # Dataset constructs this with flatnonzero, so it is already sorted
        # and unique.  Deliberately avoid an O(num_episodes) validation scan
        # here because this helper is called once per gradient update.
    end_locs = boundary_locs[np.searchsorted(boundary_locs, idxs, side="left")]
    steps = np.minimum(n_step, end_locs - idxs + 1).astype(np.int64)

    rewards_n = np.zeros(idxs.shape, dtype=np.result_type(rewards.dtype, np.float32))
    masks_n = np.ones(idxs.shape, dtype=np.result_type(masks.dtype, np.float32))
    for offset in range(n_step):
        active = offset < steps
        cur_idxs = np.minimum(idxs + offset, len(rewards) - 1)
        rewards_n += active * (discount**offset) * rewards[cur_idxs]
        masks_n *= np.where(active, masks[cur_idxs], 1.0)

    last_idxs = idxs + steps - 1
    discounts_n = (discount**steps) * masks_n
    return {
        "rewards": rewards_n.astype(np.float32),
        "masks": masks_n.astype(np.float32),
        "discounts": discounts_n.astype(np.float32),
        "terminals": terminals[last_idxs],
        "last_idxs": last_idxs,
        "steps": steps,
    }
