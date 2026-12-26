"""Train and evaluate Retimed Bellman Flows (ReBF) on offline datasets.

Supports OGBench single-task environments (state and pixel based) and D4RL
Adroit.  The runner mirrors the public PCBF runner, so the policy extractor,
optimization budget, logging, and evaluation protocol are identical when the
two critics are compared.

Usage:  python main.py --env_name=cube-double-play-singletask-task1-v0 ...
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import random
import sys
import time

# Make the local ``agents``, ``envs``, and ``utils`` packages importable no
# matter which working directory launches this script.
_RUNNER_DIR = Path(__file__).resolve().parent
if str(_RUNNER_DIR) not in sys.path:
    sys.path.insert(0, str(_RUNNER_DIR))

import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.env_utils import make_env_and_datasets
from utils.datasets import Dataset
from utils.evaluation import evaluate
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import (
    CsvLogger,
    get_exp_name,
    get_flag_dict,
    get_wandb_video,
    setup_wandb,
)


FLAGS = flags.FLAGS

flags.DEFINE_integer("enable_wandb", 0, "Whether to use Weights & Biases.")
flags.DEFINE_string("wandb_project", "rebf", "Weights & Biases project.")
flags.DEFINE_string("wandb_run_group", "debug", "Run group and output subdirectory.")
flags.DEFINE_string("wandb_mode", "offline", "Weights & Biases mode.")
flags.DEFINE_integer("seed", 0, "Random seed.")
flags.DEFINE_string(
    "env_name",
    "cube-double-play-singletask-task1-v0",
    "OGBench (*-singletask-*) or D4RL Adroit dataset name.",
)
flags.DEFINE_string("save_dir", "exp/", "Output root directory.")
flags.DEFINE_string("restore_path", None, "Checkpoint run directory or glob.")
flags.DEFINE_integer("restore_epoch", None, "Checkpoint training step to restore.")

flags.DEFINE_integer("train_steps", 1_000_000, "Number of gradient steps.")
flags.DEFINE_integer("log_interval", 5_000, "Training-log interval; zero disables it.")
flags.DEFINE_integer("eval_interval", 100_000, "Evaluation interval; zero disables it.")
flags.DEFINE_integer("save_interval", 1_000_000, "Checkpoint interval; zero disables it.")

flags.DEFINE_integer("eval_episodes", 50, "Evaluation episodes per checkpoint.")
flags.DEFINE_integer("video_episodes", 0, "Additional rendered episodes per evaluation.")
flags.DEFINE_integer("video_frame_skip", 3, "Frame skip for evaluation videos.")

flags.DEFINE_float("p_aug", None, "Probability of random-crop image augmentation.")
flags.DEFINE_integer("frame_stack", None, "Number of observation frames to stack.")

_DEFAULT_AGENT_CONFIG = str(_RUNNER_DIR / "agents" / "rebf.py")
config_flags.DEFINE_config_file(
    "agent",
    _DEFAULT_AGENT_CONFIG,
    "ReBF agent configuration file.",
    lock_config=False,
)


def _validate_flags(config):
    """Fail early on invalid values that would otherwise fail inside a JIT."""
    if FLAGS.train_steps < 1:
        raise ValueError("--train_steps must be positive")
    for name in ("log_interval", "eval_interval", "save_interval"):
        if getattr(FLAGS, name) < 0:
            raise ValueError(f"--{name} must be nonnegative")
    if FLAGS.eval_episodes < 1:
        raise ValueError("--eval_episodes must be positive")
    if FLAGS.video_episodes < 0:
        raise ValueError("--video_episodes must be nonnegative")
    if FLAGS.video_frame_skip < 1:
        raise ValueError("--video_frame_skip must be positive")
    if FLAGS.frame_stack is not None and FLAGS.frame_stack < 1:
        raise ValueError("--frame_stack must be positive")
    if FLAGS.p_aug is not None and not 0.0 <= FLAGS.p_aug <= 1.0:
        raise ValueError("--p_aug must lie in [0, 1]")
    if FLAGS.restore_path is None and FLAGS.restore_epoch is not None:
        raise ValueError("--restore_epoch requires --restore_path")
    if FLAGS.restore_path is not None and FLAGS.restore_epoch is None:
        raise ValueError("--restore_path requires --restore_epoch")

    discount = float(config["discount"])
    if not 0.0 <= discount < 1.0:
        raise ValueError("--agent.discount must lie in [0, 1)")
    n_step = int(config.get("n_step", 1))
    if n_step < 1:
        raise ValueError("--agent.n_step must be positive")
    if int(config["batch_size"]) < 1:
        raise ValueError("--agent.batch_size must be positive")
    if int(config["num_samples"]) < 1:
        raise ValueError("--agent.num_samples must be positive")
    if int(config["num_flow_steps"]) < 1:
        raise ValueError("--agent.num_flow_steps must be positive")
    if not 0.0 <= float(config["kappa"]) <= 1.0:
        raise ValueError("--agent.kappa must lie in [0, 1]")
    if not 0.0 <= float(config["rho"]) <= 1.0:
        raise ValueError("--agent.rho must lie in [0, 1]")
    if config["query"] not in ("same_time", "retimed"):
        raise ValueError("--agent.query must be 'same_time' or 'retimed'")
    if config["extractor"] not in ("pcbf", "mean_crn"):
        raise ValueError("--agent.extractor must be 'pcbf' or 'mean_crn'")


def _configure_dataset(dataset, config):
    """Attach sampling options used by both one- and multi-step targets."""
    if dataset is None:
        return None
    if not isinstance(dataset, Dataset):
        dataset = Dataset.create(**dataset)
    dataset.p_aug = FLAGS.p_aug
    dataset.frame_stack = FLAGS.frame_stack
    dataset.n_step = int(config.get("n_step", 1))
    dataset.discount = float(config["discount"])
    return dataset


def main(_):
    config = FLAGS.agent
    _validate_flags(config)

    # Set up output and logging before environment construction so every run
    # records its complete command-line configuration.
    exp_name = get_exp_name(FLAGS.seed)
    run_dir = os.path.join(FLAGS.save_dir, FLAGS.wandb_run_group, exp_name)
    os.makedirs(run_dir, exist_ok=True)
    FLAGS.save_dir = run_dir
    if FLAGS.enable_wandb:
        setup_wandb(
            wandb_output_dir=run_dir,
            project=FLAGS.wandb_project,
            group=FLAGS.wandb_run_group,
            name=exp_name,
            mode=FLAGS.wandb_mode,
        )
    with open(os.path.join(run_dir, "flags.json"), "w", encoding="utf-8") as file:
        json.dump(get_flag_dict(), file, indent=2)

    env, eval_env, train_dataset, val_dataset = make_env_and_datasets(
        FLAGS.env_name,
        frame_stack=FLAGS.frame_stack,
    )
    if FLAGS.video_episodes > 0 and "singletask" not in FLAGS.env_name:
        raise ValueError("Video rendering is supported only for OGBench single-task environments.")

    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    train_dataset = _configure_dataset(train_dataset, config)
    val_dataset = _configure_dataset(val_dataset, config)

    example_batch = train_dataset.sample(1)
    if "rewards" not in train_dataset:
        raise KeyError("The offline dataset must contain rewards")
    example_batch["min_reward"] = float(np.min(train_dataset["rewards"]))
    example_batch["max_reward"] = float(np.max(train_dataset["rewards"]))

    agent_name = config["agent_name"]
    if agent_name not in agents:
        raise ValueError(f"Unknown agent_name {agent_name!r}; available agents: {sorted(agents)}")
    agent = agents[agent_name].create(FLAGS.seed, example_batch, config)

    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # A nominal epoch is one dataset-size worth of gradient updates.  Sampling
    # remains uniform with replacement, matching the PCBF runner.
    steps_per_epoch = math.ceil(train_dataset.size / int(config["batch_size"]))
    epoch_start_time = time.time()
    epoch_wall_times = []

    train_logger = CsvLogger(os.path.join(run_dir, "train.csv"))
    eval_logger = CsvLogger(os.path.join(run_dir, "eval.csv"))
    compute_logger = CsvLogger(os.path.join(run_dir, "compute.csv"))
    first_time = time.time()
    last_time = first_time

    for step in tqdm.trange(1, FLAGS.train_steps + 1, smoothing=0.1, dynamic_ncols=True):
        batch = train_dataset.sample(int(config["batch_size"]))
        agent, update_info = agent.update(batch)

        if step % steps_per_epoch == 0:
            epoch_elapsed = time.time() - epoch_start_time
            epoch_wall_times.append(epoch_elapsed)
            epoch_start_time = time.time()
            timed_epochs = epoch_wall_times[1:] or epoch_wall_times
            epoch_metrics = {
                "time/epoch_wall_sec": epoch_elapsed,
                "time/avg_epoch_wall_sec_excl_first": sum(timed_epochs) / len(timed_epochs),
                "time/epoch_index": len(epoch_wall_times),
                "data/steps_per_epoch": steps_per_epoch,
            }
            if FLAGS.enable_wandb:
                wandb.log(epoch_metrics, step=step)
            # Keep a separate schema: CsvLogger fixes its columns on the first
            # row, so mixing sparse epoch rows into train.csv would silently
            # discard either training or timing fields.
            compute_logger.log(epoch_metrics, step=step)

        if FLAGS.log_interval and step % FLAGS.log_interval == 0:
            train_metrics = {f"training/{key}": value for key, value in update_info.items()}
            if val_dataset is not None:
                val_batch = val_dataset.sample(int(config["batch_size"]))
                _, val_info = agent.total_loss(val_batch, grad_params=None)
                train_metrics.update({f"validation/{key}": value for key, value in val_info.items()})
            train_metrics["time/epoch_time"] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics["time/total_time"] = time.time() - first_time
            last_time = time.time()
            if FLAGS.enable_wandb:
                wandb.log(train_metrics, step=step)
            train_logger.log(train_metrics, step=step)

        if FLAGS.eval_interval and (step == 1 or step % FLAGS.eval_interval == 0):
            eval_info, _, renders = evaluate(
                agent=agent,
                env=eval_env,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
            )
            eval_metrics = {f"evaluation/{key}": value for key, value in eval_info.items()}
            if FLAGS.video_episodes > 0:
                eval_metrics["video"] = get_wandb_video(renders=renders)
            if FLAGS.enable_wandb:
                wandb.log(eval_metrics, step=step)
            eval_logger.log(eval_metrics, step=step)

        if FLAGS.save_interval and step % FLAGS.save_interval == 0:
            save_agent(agent, run_dir, step)

    total_train_time_sec = time.time() - first_time
    summary = {
        "agent_name": config["agent_name"],
        "env_name": FLAGS.env_name,
        "seed": FLAGS.seed,
        "train_steps": FLAGS.train_steps,
        "train_dataset_size": int(train_dataset.size),
        "batch_size": int(config["batch_size"]),
        "n_step": int(config.get("n_step", 1)),
        "discount": float(config["discount"]),
        "query": config.get("query"),
        "kappa": config.get("kappa"),
        "rho": config.get("rho"),
        "extractor": config.get("extractor"),
        "ret_agg": str(config["ret_agg"]),
        "q_agg": str(config["q_agg"]),
        "num_samples": int(config["num_samples"]),
        "num_flow_steps": int(config["num_flow_steps"]),
        "steps_per_epoch": int(steps_per_epoch),
        "num_completed_epochs": len(epoch_wall_times),
        "total_train_time_sec": float(total_train_time_sec),
        "total_train_time_hr": float(total_train_time_sec / 3600.0),
        "avg_epoch_wall_sec_incl_first": (
            float(sum(epoch_wall_times) / len(epoch_wall_times)) if epoch_wall_times else None
        ),
        "avg_epoch_wall_sec_excl_first": (
            float(sum(epoch_wall_times[1:]) / len(epoch_wall_times[1:]))
            if len(epoch_wall_times) > 1
            else None
        ),
        "first_epoch_wall_sec": float(epoch_wall_times[0]) if epoch_wall_times else None,
    }
    summary_path = os.path.join(run_dir, "compute_summary.json")
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(f"\n[compute] summary written to {summary_path}")
    print(f"[compute] total train time: {total_train_time_sec / 3600.0:.2f} h")
    if summary["avg_epoch_wall_sec_excl_first"] is not None:
        print(
            "[compute] avg epoch time (excl. first): "
            f"{summary['avg_epoch_wall_sec_excl_first']:.1f} s"
        )

    train_logger.close()
    eval_logger.close()
    compute_logger.close()
    if FLAGS.enable_wandb:
        wandb.finish()


if __name__ == "__main__":
    app.run(main)
