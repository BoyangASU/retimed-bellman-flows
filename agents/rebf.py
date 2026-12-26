"""Retimed Bellman Flows (ReBF) agent for offline continuous control.

The actor flow, twin return-flow critics, target EMA, and default policy
extractor are inherited from the PCBF OGBench implementation.  Only the critic
target changes.  It is controlled by three independent axes:

* ``query``: where the successor velocity is queried.  ``retimed`` (ReBF) uses
  the warped time tau(t) = Gamma t / (1 - (1 - Gamma) t); ``same_time``
  recovers the PCBF family.
* ``kappa``: strength of the velocity (control-variate) correction in [0, 1].
* ``rho``: correlation between the current-path noise and the successor
  endpoint noise in [0, 1] (``rho=1`` shared, ``rho=0`` independent).

For an n-step batch, ``batch["discounts"]`` is the complete bootstrap
coefficient Gamma = gamma**L * product(masks).  When it is absent, the
one-step coefficient gamma * masks is used.
"""

from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.encoders import encoder_modules
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, ValueVectorField


_ALPHA_EPS = 1e-6
_AUX_NOISE_FOLD_IN = 0x53574246  # Fixed tag for the auxiliary successor-noise stream.


def _aggregate_twins(first, second, mode):
    """Aggregate two target critics using the PCBF convention."""
    if mode == "min":
        return jnp.minimum(first, second)
    if mode == "max":
        return jnp.maximum(first, second)
    if mode == "mean":
        return (first + second) / 2.0
    raise ValueError(f"Unknown twin aggregation mode: {mode!r}")


class ReBFAgent(flax.struct.PyTreeNode):
    """Straight current path, retimed successor query (Retimed Bellman Flows)."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    def critic_loss(self, batch, grad_params, rng):
        """Compute the unified PCBF/ReBF critic target.

        Let eps_p be the current-path noise, eps_s the correlated successor
        noise, Gamma the (possibly n-step) bootstrap coefficient, and X' the
        target-flow successor endpoint.  The common current bridge and target
        are

            Z_t = (1-t) eps_p + t (R + Gamma X'),
            B   = R + Gamma X' - eps_p,
            C   = X' - eps_p,
            u   = B + kappa * g(t) * (D - C).

        ``same_time`` uses q=(1-t)eps_p+tX', tau=t, g=Gamma.
        ``retimed`` uses alpha=1-(1-Gamma)t, tau=Gamma*t/alpha,
        q=(1-tau)eps_p+tau*X', g=Gamma/alpha.

        Importantly, C uses eps_p even when rho < 1; replacing it by eps_s
        changes the estimator.
        """
        batch_size = batch["actions"].shape[0]

        # Reuse the exact five-way PCBF split.  Derive the optional auxiliary
        # stream with fold_in, leaving actor/path/time/logging keys bitwise
        # aligned with PCBF at rho=1.
        rng, actor_rng, path_rng, time_rng, q_rng = jax.random.split(rng, 5)
        aux_rng = jax.random.fold_in(path_rng, _AUX_NOISE_FOLD_IN)

        # Sample next action A' ~ π(·|S').
        next_actions = self.sample_actions(batch["next_observations"], actor_rng)

        # eps_s = rho eps_p + sqrt(1-rho^2) eta.  rho=1 is shared noise;
        # rho=0 is independent successor noise.
        path_noises = jax.random.normal(path_rng, (batch_size, 1))
        auxiliary_noises = jax.random.normal(aux_rng, (batch_size, 1))
        rho = self.config["rho"]
        successor_noises = (
            rho * path_noises
            + jnp.sqrt(jnp.maximum(1.0 - rho**2, 0.0)) * auxiliary_noises
        )
        times = jax.random.uniform(time_rng, (batch_size, 1))

        # Successor endpoint X' = psi^1_{theta-}(eps_s | s', a').  Both target
        # critics see the same eps_s; this is the original PCBF twin setup.
        next_returns1 = self.compute_flow_returns(
            successor_noises, batch["next_observations"], next_actions,
            flow_network_name="target_critic_flow1")
        next_returns2 = self.compute_flow_returns(
            successor_noises, batch["next_observations"], next_actions,
            flow_network_name="target_critic_flow2")
        next_returns = _aggregate_twins(
            next_returns1, next_returns2, self.config["ret_agg"])

        # Use reshape rather than expand_dims so both [B] and [B, 1] batch
        # fields have the required scalar-return shape [B, 1].
        rewards = jnp.asarray(batch["rewards"], dtype=path_noises.dtype).reshape(
            batch_size, 1)
        if "discounts" in batch:
            # n-step contract: already equals gamma**steps * product(masks).
            gamma_tilde = jnp.asarray(
                batch["discounts"], dtype=path_noises.dtype).reshape(batch_size, 1)
        else:
            masks = jnp.asarray(batch["masks"], dtype=path_noises.dtype).reshape(
                batch_size, 1)
            gamma_tilde = self.config["discount"] * masks

        # The successor is irrelevant at an absorbing transition.  Masking it
        # explicitly matches the toy reference and prevents a terminal target
        # from becoming NaN through the otherwise harmless product 0 * X'.
        next_returns = jnp.where(gamma_tilde > 0.0, next_returns, 0.0)

        # Straight current bridge to the n-step Bellman endpoint.
        noisy_returns = (
            (1.0 - times) * path_noises
            + times * (rewards + gamma_tilde * next_returns)
        )
        bcfm_target = rewards + gamma_tilde * next_returns - path_noises
        sample_velocity = next_returns - path_noises  # C; always eps_p.

        if self.config["query"] == "same_time":
            query_returns = (
                (1.0 - times) * path_noises + times * next_returns
            )
            query_times = times
            gain = gamma_tilde
        elif self.config["query"] == "retimed":
            alpha = jnp.maximum(
                1.0 - (1.0 - gamma_tilde) * times, _ALPHA_EPS)
            raw_query_times = gamma_tilde * times / alpha
            time_eps = self.config["query_time_eps"]
            if time_eps > 0.0:
                query_times = jnp.clip(
                    raw_query_times, time_eps, 1.0 - time_eps)
            else:
                query_times = raw_query_times

            # This stable affine form is algebraically identical to
            # (noisy_returns - times * rewards) / alpha when no clipping is
            # requested.  If query_time_eps is nonzero, use the clipped time
            # here as well so the queried point and time remain on one path.
            query_returns = (
                (1.0 - query_times) * path_noises
                + query_times * next_returns
            )
            gain = gamma_tilde / alpha
        else:
            raise ValueError(f"Unknown query geometry: {self.config['query']!r}")

        successor_velocity1 = self.network.select("target_critic_flow1")(
            query_returns, query_times, batch["next_observations"], next_actions)
        successor_velocity2 = self.network.select("target_critic_flow2")(
            query_returns, query_times, batch["next_observations"], next_actions)
        successor_velocity = _aggregate_twins(
            successor_velocity1,
            successor_velocity2,
            self.config["ret_agg"],
        )

        # Avoid 0 * NaN contamination on terminal/success transitions.  The
        # selected value is immaterial there because gain is exactly zero.
        successor_velocity = jnp.where(
            gamma_tilde > 0.0, successor_velocity, -path_noises)

        correction = successor_velocity - sample_velocity
        target_vector_field = jax.lax.stop_gradient(
            bcfm_target + self.config["kappa"] * gain * correction)

        # Predict vector field
        vector_field1 = self.network.select("critic_flow1")(
            noisy_returns, times, batch["observations"], batch["actions"], params=grad_params)
        vector_field2 = self.network.select("critic_flow2")(
            noisy_returns, times, batch["observations"], batch["actions"], params=grad_params)

        critic_loss = ((vector_field1 - target_vector_field) ** 2 +
                       (vector_field2 - target_vector_field) ** 2).mean()

        # Logging
        q_noises = jax.random.normal(q_rng, (batch_size, 1))
        q1 = (q_noises + self.network.select("critic_flow1")(
            q_noises, jnp.zeros_like(q_noises), batch["observations"], batch["actions"])).squeeze(-1)
        q2 = (q_noises + self.network.select("critic_flow2")(
            q_noises, jnp.zeros_like(q_noises), batch["observations"], batch["actions"])).squeeze(-1)
        if self.config["clip_flow_returns"]:
            q1 = jnp.clip(q1, self.config["min_reward"] / (1 - self.config["discount"]),
                          self.config["max_reward"] / (1 - self.config["discount"]))
            q2 = jnp.clip(q2, self.config["min_reward"] / (1 - self.config["discount"]),
                          self.config["max_reward"] / (1 - self.config["discount"]))
        if self.config["q_agg"] == "min":
            q = jnp.minimum(q1, q2)
        elif self.config["q_agg"] == "max":
            q = jnp.maximum(q1, q2)
        else:
            q = (q1 + q2) / 2

        return critic_loss, {
            "critic_loss": critic_loss,
            "q_mean": q.mean(),
            "q_max": q.max(),
            "q_min": q.min(),
            "bootstrap_discount_mean": gamma_tilde.mean(),
            "correction_abs_mean": jnp.abs(correction).mean(),
            "target_abs_mean": jnp.abs(target_vector_field).mean(),
        }

    def actor_loss(self, batch, grad_params, rng):
        """Compute the BC flow actor loss (same as Value Flows)."""
        batch_size, action_dim = batch["actions"].shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch["actions"]
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select("actor_flow")(
            batch["observations"], x_t, t, params=grad_params
        )
        actor_loss = jnp.mean((pred - vel) ** 2)
        return actor_loss, {"actor_loss": actor_loss}

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        info = {}
        rng = rng if rng is not None else self.rng
        rng, critic_rng, actor_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f"critic/{k}"] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f"actor/{k}"] = v

        loss = critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config["tau"] + tp * (1 - self.config["tau"]),
            self.network.params[f"modules_{module_name}"],
            self.network.params[f"modules_target_{module_name}"],
        )
        network.params[f"modules_target_{module_name}"] = new_target_params

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)

        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, "critic_flow1")
        self.target_update(new_network, "critic_flow2")

        return self.replace(network=new_network, rng=new_rng), info

    @partial(jax.jit, static_argnames=("flow_network_name",))
    def compute_flow_returns(
        self,
        noises,
        observations,
        actions,
        init_times=None,
        end_times=None,
        flow_network_name="critic_flow",
    ):
        """Compute returns from the return flow model."""
        noisy_returns = noises
        if init_times is None:
            init_times = jnp.zeros((*noisy_returns.shape[:-1], 1), dtype=noisy_returns.dtype)
        if end_times is None:
            end_times = jnp.ones((*noisy_returns.shape[:-1], 1), dtype=noisy_returns.dtype)
        step_size = (end_times - init_times) / self.config["num_flow_steps"]

        def func(carry, i):
            (noisy_returns,) = carry
            times = i * step_size + init_times
            vector_field = self.network.select(flow_network_name)(
                noisy_returns, times, observations, actions
            )
            new_noisy_returns = noisy_returns + step_size * vector_field
            if self.config["clip_flow_returns"]:
                new_noisy_returns = jnp.clip(
                    new_noisy_returns,
                    self.config["min_reward"] / (1 - self.config["discount"]),
                    self.config["max_reward"] / (1 - self.config["discount"]),
                )
            return (new_noisy_returns,), None

        (noisy_returns,), _ = jax.lax.scan(
            func, (noisy_returns,), jnp.arange(self.config["num_flow_steps"])
        )
        return noisy_returns

    @jax.jit
    def compute_flow_actions(self, noises, observations, init_times=None, end_times=None):
        """Compute actions from the BC flow model."""
        noisy_actions = noises
        if init_times is None:
            init_times = jnp.zeros((*noisy_actions.shape[:-1], 1), dtype=noisy_actions.dtype)
        if end_times is None:
            end_times = jnp.ones((*noisy_actions.shape[:-1], 1), dtype=noisy_actions.dtype)
        step_size = (end_times - init_times) / self.config["num_flow_steps"]

        def func(carry, i):
            (noisy_actions,) = carry
            times = i * step_size + init_times
            vector_field = self.network.select("actor_flow")(
                observations, noisy_actions, times
            )
            new_noisy_actions = noisy_actions + vector_field * step_size
            if self.config["clip_flow_actions"]:
                new_noisy_actions = jnp.clip(new_noisy_actions, -1, 1)
            return (new_noisy_actions,), None

        (noisy_actions,), _ = jax.lax.scan(
            func, (noisy_actions,), jnp.arange(self.config["num_flow_steps"])
        )
        if not self.config["clip_flow_actions"]:
            noisy_actions = jnp.clip(noisy_actions, -1, 1)
        return noisy_actions

    @jax.jit
    def sample_actions(self, observations, seed=None, temperature=1.0):
        """Sample actor-flow candidates and select one with the return critics.

        ``extractor='pcbf'`` is intentionally the original PCBF implementation:
        one independent return noise per action candidate, a one-step t=0
        critic score, twin aggregation, and hard argmax.  ``mean_crn`` is an
        optional ablation that averages several return particles while sharing
        those particles across candidates (common random numbers).

        ``temperature`` is retained for compatibility with the common OGBench
        evaluation interface but is intentionally unused, exactly as in the
        deployed PCBF extractor.  A PRNG ``seed`` is required because both the
        action candidates and their return scores are stochastic.
        """
        if seed is None:
            raise ValueError("sample_actions requires a JAX PRNG key in seed")
        action_seed, q_seed = jax.random.split(seed, 2)
        actor_noises = jax.random.normal(
            action_seed,
            (*observations.shape[: -len(self.config["ob_dims"])],
             self.config["num_samples"], self.config["action_dim"])
        )
        expand_axis = -(len(self.config["ob_dims"]) + 1)
        n_observations = jnp.repeat(
            jnp.expand_dims(observations, expand_axis),
            self.config["num_samples"],
            axis=expand_axis,
        )

        flow_actions = self.compute_flow_actions(actor_noises, n_observations)

        prefix_shape = observations.shape[: -len(self.config["ob_dims"])]
        if self.config["extractor"] == "pcbf":
            # Keep this branch byte-for-byte equivalent in its stochastic and
            # numerical behavior to PCBF's deployed OGBench extractor.
            q_noises = jax.random.normal(
                q_seed,
                (*prefix_shape, self.config["num_samples"], 1)
            )
            q1 = (q_noises + self.network.select("critic_flow1")(
                q_noises, jnp.zeros_like(q_noises), n_observations, flow_actions)).squeeze(-1)
            q2 = (q_noises + self.network.select("critic_flow2")(
                q_noises, jnp.zeros_like(q_noises), n_observations, flow_actions)).squeeze(-1)
        elif self.config["extractor"] == "mean_crn":
            num_return_samples = self.config["extractor_num_return_samples"]

            # Shape [..., 1, M, 1], then broadcast the same M noises over K
            # candidate actions.  CRN affects extraction only; it is unrelated
            # to the critic-training correlation rho.
            shared_q_noises = jax.random.normal(
                q_seed, (*prefix_shape, 1, num_return_samples, 1))
            q_noises = jnp.broadcast_to(
                shared_q_noises,
                (*prefix_shape, self.config["num_samples"], num_return_samples, 1),
            )

            # Add the return-particle axis immediately before observation and
            # action feature dimensions: [..., K, M, ob...] and [..., K, M, A].
            particle_ob_axis = -(len(self.config["ob_dims"]) + 1)
            particle_observations = jnp.repeat(
                jnp.expand_dims(n_observations, particle_ob_axis),
                num_return_samples,
                axis=particle_ob_axis,
            )
            particle_actions = jnp.repeat(
                jnp.expand_dims(flow_actions, -2),
                num_return_samples,
                axis=-2,
            )
            q1_particles = (q_noises + self.network.select("critic_flow1")(
                q_noises,
                jnp.zeros_like(q_noises),
                particle_observations,
                particle_actions,
            )).squeeze(-1)
            q2_particles = (q_noises + self.network.select("critic_flow2")(
                q_noises,
                jnp.zeros_like(q_noises),
                particle_observations,
                particle_actions,
            )).squeeze(-1)

            # Aggregate return particles before aggregating twin critics.
            if self.config["clip_flow_returns"]:
                return_low = self.config["min_reward"] / (1 - self.config["discount"])
                return_high = self.config["max_reward"] / (1 - self.config["discount"])
                q1_particles = jnp.clip(q1_particles, return_low, return_high)
                q2_particles = jnp.clip(q2_particles, return_low, return_high)
            q1 = q1_particles.mean(axis=-1)
            q2 = q2_particles.mean(axis=-1)
        else:
            raise ValueError(f"Unknown policy extractor: {self.config['extractor']!r}")

        if self.config["clip_flow_returns"]:
            q1 = jnp.clip(q1, self.config["min_reward"] / (1 - self.config["discount"]),
                          self.config["max_reward"] / (1 - self.config["discount"]))
            q2 = jnp.clip(q2, self.config["min_reward"] / (1 - self.config["discount"]),
                          self.config["max_reward"] / (1 - self.config["discount"]))
        q = _aggregate_twins(q1, q2, self.config["q_agg"])

        if len(q.shape) > 1:
            actions = flow_actions[jnp.arange(q.shape[0]), jnp.argmax(q, axis=-1)]
        else:
            actions = flow_actions[jnp.argmax(q, axis=-1)]
        return actions

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_observations = example_batch["observations"]
        ex_actions = example_batch["actions"]
        if ex_actions.ndim != 2:
            raise ValueError(
                f"Expected batched flat actions [B, A], got {ex_actions.shape}"
            )
        if ex_observations.ndim < 2:
            raise ValueError(
                "Expected observations with a leading batch dimension, got "
                f"{ex_observations.shape}"
            )
        ex_returns = ex_actions[..., :1]
        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape[1:]
        action_dim = ex_actions.shape[-1]
        min_reward = example_batch["min_reward"]
        max_reward = example_batch["max_reward"]

        # These values control Python branches or JAX array shapes and are
        # therefore static once the agent is jitted.  Validate/canonicalize
        # them before storing the immutable non-PyTree config.
        for name in (
            "batch_size",
            "n_step",
            "num_samples",
            "num_flow_steps",
            "extractor_num_return_samples",
        ):
            value = config[name]
            if int(value) != value or int(value) < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
            config[name] = int(value)
        if not 0.0 <= float(config["discount"]) < 1.0:
            raise ValueError("discount must lie in [0, 1)")
        if not 0.0 <= float(config["tau"]) <= 1.0:
            raise ValueError("tau must lie in [0, 1]")
        if float(config["lr"]) <= 0.0:
            raise ValueError("lr must be positive")
        if min_reward > max_reward:
            raise ValueError("min_reward cannot exceed max_reward")
        if config["encoder"] is not None and config["encoder"] not in encoder_modules:
            raise ValueError(
                f"Unknown encoder {config['encoder']!r}; "
                f"available encoders: {sorted(encoder_modules)}"
            )

        encoders = {}
        if config["encoder"] is not None:
            encoder_module = encoder_modules[config["encoder"]]
            encoders["critic_flow"] = encoder_module()
            encoders["target_critic_flow"] = encoder_module()
            encoders["actor_flow"] = encoder_module()

        critic_flow1_def = ValueVectorField(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["value_layer_norm"],
            num_ensembles=1,
            encoder=encoders.get("critic_flow"),
        )
        critic_flow2_def = ValueVectorField(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["value_layer_norm"],
            num_ensembles=1,
            encoder=encoders.get("critic_flow"),
        )
        target_critic_flow1_def = ValueVectorField(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["value_layer_norm"],
            num_ensembles=1,
            encoder=encoders.get("target_critic_flow"),
        )
        target_critic_flow2_def = ValueVectorField(
            hidden_dims=config["value_hidden_dims"],
            layer_norm=config["value_layer_norm"],
            num_ensembles=1,
            encoder=encoders.get("target_critic_flow"),
        )
        actor_flow_def = ActorVectorField(
            hidden_dims=config["actor_hidden_dims"],
            action_dim=action_dim,
            layer_norm=config["actor_layer_norm"],
            encoder=encoders.get("actor_flow"),
        )

        network_info = dict(
            critic_flow1=(critic_flow1_def, (ex_returns, ex_times, ex_observations, ex_actions)),
            critic_flow2=(critic_flow2_def, (ex_returns, ex_times, ex_observations, ex_actions)),
            target_critic_flow1=(target_critic_flow1_def, (ex_returns, ex_times, ex_observations, ex_actions)),
            target_critic_flow2=(target_critic_flow2_def, (ex_returns, ex_times, ex_observations, ex_actions)),
            actor_flow=(actor_flow_def, (ex_observations, ex_actions, ex_times)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config["lr"])
        # Flax versions differ on whether Module.init returns a mutable dict or
        # FrozenDict.  Canonicalize to a mutable tree, initialize targets from
        # the online critics, and only then construct the optimizer state.
        network_params = flax.core.unfreeze(
            network_def.init(init_rng, **network_args)["params"]
        )
        network_params["modules_target_critic_flow1"] = (
            network_params["modules_critic_flow1"]
        )
        network_params["modules_target_critic_flow2"] = (
            network_params["modules_critic_flow2"]
        )
        network = TrainState.create(network_def, network_params, tx=network_tx)

        config["ob_dims"] = ob_dims
        config["action_dim"] = action_dim
        config["min_reward"] = min_reward
        config["max_reward"] = max_reward
        config["kappa"] = float(config["kappa"])
        config["rho"] = float(config["rho"])
        config["query_time_eps"] = float(config["query_time_eps"])

        if config["query"] not in ("same_time", "retimed"):
            raise ValueError("query must be 'same_time' or 'retimed'")
        if not 0.0 <= config["kappa"] <= 1.0:
            raise ValueError("kappa must lie in [0, 1]")
        if not 0.0 <= config["rho"] <= 1.0:
            raise ValueError("rho must lie in [0, 1]")
        if not 0.0 <= config["query_time_eps"] < 0.5:
            raise ValueError("query_time_eps must lie in [0, 0.5)")
        if config["ret_agg"] not in ("min", "max", "mean"):
            raise ValueError("ret_agg must be 'min', 'max', or 'mean'")
        if config["q_agg"] not in ("min", "max", "mean"):
            raise ValueError("q_agg must be 'min', 'max', or 'mean'")
        if config["extractor"] not in ("pcbf", "mean_crn"):
            raise ValueError("extractor must be 'pcbf' or 'mean_crn'")
        if config["extractor_num_return_samples"] < 1:
            raise ValueError("extractor_num_return_samples must be positive")
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name="rebf",
            ob_dims=ml_collections.config_dict.placeholder(list),
            action_dim=ml_collections.config_dict.placeholder(int),
            min_reward=ml_collections.config_dict.placeholder(float),
            max_reward=ml_collections.config_dict.placeholder(float),
            lr=3e-4,
            batch_size=256,
            actor_hidden_dims=(512, 512, 512, 512),
            value_hidden_dims=(512, 512, 512, 512),
            actor_layer_norm=True,
            value_layer_norm=True,
            discount=0.99,
            n_step=1,
            # Critic target (see the README for the per-domain values used in
            # the paper; every launch script passes them explicitly).
            query="retimed",
            kappa=0.5,
            rho=1.0,
            query_time_eps=0.0,
            tau=0.005,
            ret_agg="max",
            q_agg="max",
            clip_flow_actions=True,
            clip_flow_returns=True,
            num_samples=16,
            num_flow_steps=10,
            # Default is exactly the deployed PCBF policy extractor.
            extractor="pcbf",
            extractor_num_return_samples=8,
            encoder=ml_collections.config_dict.placeholder(str),
        )
    )
    return config

