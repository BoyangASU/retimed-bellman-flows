from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from flax.core.frozen_dict import FrozenDict

from utils.nstep import compute_nstep_fields


def get_size(data):
    """Return the size of the dataset."""
    sizes = jax.tree_util.tree_map(lambda arr: len(arr), data)
    return max(jax.tree_util.tree_leaves(sizes))


@partial(jax.jit, static_argnames=('padding',))
def random_crop(img, crop_from, padding):
    """Randomly crop an image.

    Args:
        img: Image to crop.
        crop_from: Coordinates to crop from.
        padding: Padding size.
    """
    padded_img = jnp.pad(img, ((padding, padding), (padding, padding), (0, 0)), mode='edge')
    return jax.lax.dynamic_slice(padded_img, crop_from, img.shape)


@partial(jax.jit, static_argnames=('padding',))
def batched_random_crop(imgs, crop_froms, padding):
    """Batched version of random_crop."""
    return jax.vmap(random_crop, (0, 0, None))(imgs, crop_froms, padding)


class Dataset(FrozenDict):
    """Dataset class."""

    @classmethod
    def create(cls, freeze=True, **fields):
        """Create a dataset from the fields.

        Args:
            freeze: Whether to freeze the arrays.
            **fields: Keys and values of the dataset.
        """
        data = fields
        assert 'observations' in data
        if freeze:
            jax.tree_util.tree_map(lambda arr: arr.setflags(write=False), data)
        return cls(data)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = get_size(self._dict)
        self.frame_stack = None  # Number of frames to stack; set outside the class.
        self.p_aug = None  # Image augmentation probability; set outside the class.
        self.return_next_actions = False  # Whether to additionally return next actions; set outside the class.
        self.n_step = 1  # Maximum TD horizon; configured by main.py.
        self.discount = 0.99  # One-step discount used to build n-step rewards.

        # Compute terminal and initial locations.
        self.terminal_locs = np.nonzero(self['terminals'] > 0)[0]
        self.initial_locs = np.concatenate([[0], self.terminal_locs[:-1] + 1])
        # N-step sampling must also stop at a zero bootstrap mask, which need
        # not coincide with an episode/time-limit boundary.  Precompute this
        # index once: rebuilding it inside every minibatch would scan the full
        # OGBench dataset on every gradient update.
        self.nstep_boundary_locs = np.flatnonzero(
            (np.asarray(self['terminals']) > 0)
            | (np.asarray(self['masks']) <= 0)
        ).astype(np.int64)
        if (
            len(self.nstep_boundary_locs) == 0
            or self.nstep_boundary_locs[-1] != self.size - 1
        ):
            self.nstep_boundary_locs = np.concatenate(
                [self.nstep_boundary_locs, np.asarray([self.size - 1], dtype=np.int64)]
            )

    def get_random_idxs(self, num_idxs):
        """Return `num_idxs` random indices."""
        return np.random.randint(self.size, size=num_idxs)

    def sample(self, batch_size: int, idxs=None):
        """Sample a batch of transitions."""
        if idxs is None:
            idxs = self.get_random_idxs(batch_size)
        idxs = np.asarray(idxs, dtype=np.int64)
        batch = self.get_subset(idxs)

        # Convert each sampled transition into an episode-safe n-step
        # transition.  For n_step=1 this is exactly the original transition,
        # with the additional explicit bootstrap coefficient
        # discounts = gamma * mask.
        if self.n_step == 1:
            # Preserve the deployed PCBF transition batch exactly and only add
            # its explicit bootstrap coefficient.  Besides being clearer, this
            # avoids n-step indexing overhead in the primary one-step baseline.
            last_idxs = idxs
            batch['discounts'] = (
                self.discount * np.asarray(batch['masks'])
            ).astype(np.float32)
        else:
            nstep = compute_nstep_fields(
                rewards=self['rewards'],
                masks=self['masks'],
                terminals=self['terminals'],
                idxs=idxs,
                n_step=self.n_step,
                discount=self.discount,
                boundary_locs=self.nstep_boundary_locs,
            )
            last_idxs = nstep.pop('last_idxs')
            nstep.pop('steps')
            batch.update(nstep)
            batch['next_observations'] = jax.tree_util.tree_map(
                lambda arr: arr[last_idxs], self['next_observations']
            )
        if self.return_next_actions:
            # This field is intentionally unused by ReBF, whose next
            # action is selected by the same PCBF extractor.  Keep the option
            # correct for callers that explicitly request it.
            next_action_idxs = np.minimum(last_idxs + 1, self.size - 1)
            batch['next_actions'] = self['actions'][next_action_idxs]

        if self.frame_stack is not None:
            # Stack frames.
            initial_state_idxs = self.initial_locs[np.searchsorted(self.initial_locs, idxs, side='right') - 1]
            obs = []  # Will be [ob[t - frame_stack + 1], ..., ob[t]].
            for i in reversed(range(self.frame_stack)):
                # Use the initial state if the index is out of bounds.
                cur_idxs = np.maximum(idxs - i, initial_state_idxs)
                obs.append(jax.tree_util.tree_map(lambda arr: arr[cur_idxs], self['observations']))
            # Stack frames ending at the n-step endpoint.  This reduces to the
            # original code when last_idxs == idxs.
            next_initial_state_idxs = self.initial_locs[
                np.searchsorted(self.initial_locs, last_idxs, side='right') - 1
            ]
            next_obs = []
            for i in reversed(range(self.frame_stack - 1)):
                cur_idxs = np.maximum(last_idxs - i, next_initial_state_idxs)
                next_obs.append(jax.tree_util.tree_map(lambda arr: arr[cur_idxs], self['observations']))
            next_obs.append(jax.tree_util.tree_map(lambda arr: arr[last_idxs], self['next_observations']))

            batch['observations'] = jax.tree_util.tree_map(lambda *args: np.concatenate(args, axis=-1), *obs)
            batch['next_observations'] = jax.tree_util.tree_map(lambda *args: np.concatenate(args, axis=-1), *next_obs)
        if self.p_aug is not None:
            # Apply random-crop image augmentation.
            if np.random.rand() < self.p_aug:
                self.augment(batch, ['observations', 'next_observations'])
        return batch

    def get_subset(self, idxs):
        """Return a subset of the dataset given the indices."""
        result = jax.tree_util.tree_map(lambda arr: arr[idxs], self._dict)
        if self.return_next_actions:
            # WARNING: This is incorrect at the end of the trajectory. Use with caution.
            result['next_actions'] = self._dict['actions'][np.minimum(idxs + 1, self.size - 1)]
        return result

    def augment(self, batch, keys):
        """Apply image augmentation to the given keys."""
        padding = 3
        batch_size = len(batch[keys[0]])
        crop_froms = np.random.randint(0, 2 * padding + 1, (batch_size, 2))
        crop_froms = np.concatenate([crop_froms, np.zeros((batch_size, 1), dtype=np.int64)], axis=1)
        for key in keys:
            batch[key] = jax.tree_util.tree_map(
                lambda arr: np.array(batched_random_crop(arr, crop_froms, padding)) if len(arr.shape) == 4 else arr,
                batch[key],
            )


class ReplayBuffer(Dataset):
    """Replay buffer class.

    This class extends Dataset to support adding transitions.
    """

    @classmethod
    def create(cls, transition, size):
        """Create a replay buffer from the example transition.

        Args:
            transition: Example transition (dict).
            size: Size of the replay buffer.
        """

        def create_buffer(example):
            example = np.array(example)
            return np.zeros((size, *example.shape), dtype=example.dtype)

        buffer_dict = jax.tree_util.tree_map(create_buffer, transition)
        return cls(buffer_dict)

    @classmethod
    def create_from_initial_dataset(cls, init_dataset, size):
        """Create a replay buffer from the initial dataset.

        Args:
            init_dataset: Initial dataset.
            size: Size of the replay buffer.
        """

        def create_buffer(init_buffer):
            buffer = np.zeros((size, *init_buffer.shape[1:]), dtype=init_buffer.dtype)
            buffer[: len(init_buffer)] = init_buffer
            return buffer

        buffer_dict = jax.tree_util.tree_map(create_buffer, init_dataset)
        dataset = cls(buffer_dict)
        dataset.size = dataset.pointer = get_size(init_dataset)
        return dataset

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.max_size = get_size(self._dict)
        self.size = 0
        self.pointer = 0

    def add_transition(self, transition):
        """Add a transition to the replay buffer."""

        def set_idx(buffer, new_element):
            buffer[self.pointer] = new_element

        jax.tree_util.tree_map(set_idx, self._dict, transition)
        self.pointer = (self.pointer + 1) % self.max_size
        self.size = max(self.pointer, self.size)

    def clear(self):
        """Clear the replay buffer."""
        self.size = self.pointer = 0
