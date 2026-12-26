<h1 align="center">Retimed Bellman Flows: Escaping the Impossible Triangle of Velocity Bootstrapping</h1>

<p align="center">
  Official implementation of <b>Retimed Bellman Flows: Escaping the Impossible Triangle of Velocity Bootstrapping</b>
  <br>
  Boyang Xu, Shengzhe Chen, Hao Yan
  <br>
  <i>ICLR 2027</i>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2609.32828"><img src="https://img.shields.io/badge/arXiv-2609.32828-b31b1b.svg" alt="Paper"></a>
  <a href="https://github.com/BoyangASU/retimed-bellman-flows"><img src="https://img.shields.io/badge/GitHub-Code-blue.svg" alt="Code"></a>
  <a href="https://iclr.cc"><img src="https://img.shields.io/badge/ICLR-2027-4b44ce.svg" alt="ICLR 2027"></a>
</p>

<p align="center">
  <img src="figures/three_ways.png" width="800">
  <br>
  <em><b>Figure 1.</b> Three ways to bootstrap a velocity. (a) Value Flows: same-time affine map, but the path does not start from Gaussian noise. (b) PCBF: source-consistent and same-time, with a residual in the source noise. (c) ReBF: retimed affine query with independent successor noise. (S) source consistency, (A) affinity, (U) unbiased target.</em>
</p>

## Overview

Flow critics learn a return distribution by transporting Gaussian noise to
Bellman targets with a velocity field. Velocity bootstrapping stabilizes this
by regressing onto a target built from a frozen successor ("teacher") critic.
On straight flow paths, no residual-free same-time affine map can keep the
Gaussian source and give an unbiased target. Value Flows gives up the Gaussian
source, and PCBF gives up the affine link.

ReBF keeps the source-consistent path of
[Path-Coupled Bellman Flows (PCBF)](https://github.com/BoyangASU/path-coupled-bellman-flows)
and changes **where the successor velocity is queried**: it reads the teacher
at an earlier, retimed flow time and generates the successor return with
independent noise. With a coupling-matched teacher, the target is conditionally
unbiased, preserves the Bellman fixed point, and contracts in Wasserstein
distance. The retimed clock depends only on the discount and the flow time, so
it adds no hyperparameter and no network evaluation.

**Current path.** For a transition $(s, a, R, s')$ with bootstrap coefficient
$\Gamma = \gamma \cdot \text{mask}$, a successor endpoint
$X' = \psi^1_{\theta^-}(\varepsilon_s \mid s', a')$, and path noise $\varepsilon$:

$$Z_t = (1-t)\,\varepsilon + t\,(R + \Gamma X'), \qquad B = R + \Gamma X' - \varepsilon, \qquad C = X' - \varepsilon .$$

$B$ is the plain (unbiased, high-variance) Bellman flow-matching target, and
$C$ is the successor's sample velocity.

**Retimed query.** The current path at time $t$ corresponds to the point
$(Z_t - tR)/\alpha(t)$ on the successor's straight path, reached at a
*different* flow time:

$$\alpha(t) = 1 - (1-\Gamma)\,t, \qquad \tau(t) = \frac{\Gamma t}{\alpha(t)}, \qquad q = (1-\tau)\,\varepsilon + \tau X' .$$

ReBF queries the target successor flow there and uses it as a control variate:

$$u = B + \kappa\,\frac{\Gamma}{\alpha(t)}\,\big(v_{\theta^-}(q, \tau \mid s', a') - C\big).$$

- `query=same_time` replaces $(\tau, \Gamma/\alpha)$ with $(t, \Gamma)$. With
  shared noise ($\rho = 1$) this is exactly the PCBF $\lambda$-target, with
  $\lambda = \kappa\gamma$.
- $\kappa \in [0, 1]$ sets the strength of the velocity correction. $\kappa = 0$
  is the uncorrected target $B$.
- $\rho \in [0, 1]$ correlates the successor endpoint noise with the path noise:
  $\varepsilon_s = \rho\,\varepsilon + \sqrt{1-\rho^2}\,\eta$. $C$ always uses
  the path noise $\varepsilon$. $\rho = 0$ (decoupled generation) is what makes
  the retimed target unbiased in the theory.

The actor (a behavior-cloned action flow), twin return critics, target EMA,
policy extractor (best of 16 actor samples scored by the critic), and
evaluation protocol are unchanged from PCBF. A paired comparison therefore
differs only in the critic target.

## Installation

```bash
conda create -n rebf python=3.10.13 -y
conda activate rebf
conda install -c conda-forge glew mesalib -y
pip install -r requirements.txt
```

D4RL Adroit tasks additionally need the legacy `d4rl` / `gym` / `mujoco-py`
stack. It is imported only when an Adroit dataset is requested, so OGBench runs
do not need it.

## Usage

### One run

```bash
python main.py \
  --env_name=cube-double-play-singletask-task1-v0 \
  --agent.discount=0.995 \
  --agent.query=retimed \
  --agent.kappa=0.9 \
  --agent.rho=0.0 \
  --agent.ret_agg=max --agent.q_agg=max \
  --seed=0
```

Output goes to `exp/<wandb_run_group>/<run_name>/`:

| File | Content |
|---|---|
| `flags.json` | Full configuration of the run |
| `train.csv` | Training losses every `--log_interval` steps |
| `eval.csv` | Evaluation metrics; `evaluation/success` is the success rate |
| `compute.csv`, `compute_summary.json` | Wall-clock timing |
| `params_<step>.pkl` | Checkpoints every `--save_interval` steps |

### Paper settings

[scripts/run.sh](scripts/run.sh) holds the hyperparameters used in the paper.
It loops over tasks and seeds:

```bash
bash scripts/run.sh cube-double                     # 5 tasks x 8 seeds
SEEDS="0" TASKS="2" bash scripts/run.sh puzzle-4x4  # one task, one seed
MODE=smoke SEEDS=0 TASKS=1 bash scripts/run.sh scene  # 1K-step install check
bash scripts/run.sh hammer-cloned --enable_wandb=1  # extra flags go to main.py
```

Every setting uses `query=retimed`, `n_step=1`, and the PCBF extractor. The
twin aggregation is the same for the target (`ret_agg`) and for action scoring
(`q_agg`).

| Domain | γ | κ | ρ | Aggregation |
|---|---:|---:|---:|:---:|
| `cube-double-play` | 0.995 | 0.9 | 0 | `max` |
| `cube-triple-play` | 0.995 | 0.6 | 0 | `mean` |
| `puzzle-4x4-play` | 0.99 | 0.9 | 1 | `mean` |
| `scene-play` | 0.99 | 0.0 | 0 | `mean` |
| `visual-cube-double-play` | 0.995 | 0.9 | 1 | `mean` |
| `visual-antmaze-teleport-navigate` | 0.99 | 0.6 | 1 | `mean` |

Pixel-based tasks also pass `--agent.encoder=impala_small --p_aug=0.5 --frame_stack=3`.

D4RL Adroit (γ = 0.99, aggregation `mean`, κ and ρ chosen per task):

| Task | κ | ρ | Task | κ | ρ |
|---|---:|---:|---|---:|---:|
| `pen-cloned` | 0.1 | 1 | `pen-expert` | 0.5 | 0 |
| `door-cloned` | 0.8 | 0 | `door-expert` | 0.5 | 0 |
| `hammer-cloned` | 0.7 | 0 | `hammer-expert` | 0.7 | 0 |
| `relocate-cloned` | 0.1 | 0 | `relocate-expert` | 0.0 | 1 |

<details>
<summary><b>Common hyperparameters (click to expand)</b></summary>

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 3×10⁻⁴ |
| Batch size | 256 |
| MLP hidden dims (actor and critics) | (512, 512, 512, 512) |
| Layer norm | Yes |
| Flow steps (Euler) | 10 |
| Candidate actions | 16 |
| Target network τ | 0.005 |
| Return critics | 2 |
| Training steps | 1M |
| Evaluation | 50 episodes every 100K steps |

</details>

### Comparing with PCBF

PCBF is the `same_time` member of the same family. To reproduce a PCBF run with
$(\gamma, \lambda)$, set `query=same_time`, `rho=1`, and `kappa = λ/γ`. Then
switch to `query=retimed` and keep everything else fixed:

```bash
# PCBF, gamma=0.995, lambda=0.6
python main.py --env_name=cube-double-play-singletask-task1-v0 --agent.discount=0.995 \
  --agent.query=same_time --agent.rho=1.0 --agent.kappa=0.6030150753768844 --wandb_run_group=pcbf
# Same run with the retimed query
python main.py --env_name=cube-double-play-singletask-task1-v0 --agent.discount=0.995 \
  --agent.query=retimed   --agent.rho=1.0 --agent.kappa=0.6030150753768844 --wandb_run_group=rebf
```

### Multi-step targets

`--agent.n_step=N` uses N-step returns. The sampler stops at episode boundaries
and returns the true per-sample bootstrap coefficient: a segment that ends after
`L < N` steps uses `γ^L`. All paper results use `n_step=1`.

### Rendering a demo GIF

```bash
MUJOCO_GL=egl python render_demo.py \
  --run_dir=exp/cube-double_task1/sd000_... \
  --restore_epoch=1000000 \
  --num_episodes=30 --num_keep=3 \
  --out=figures/demo_cube_double_task1.gif
```

The environment and agent settings are read from the run's `flags.json`.

### Flags

| Flag | Default | Meaning |
|---|---|---|
| `--env_name` | `cube-double-play-singletask-task1-v0` | OGBench (`*-singletask-*`) or D4RL Adroit dataset |
| `--agent.discount` | `0.99` | Discount γ |
| `--agent.query` | `retimed` | `retimed` (ReBF) or `same_time` (PCBF family) |
| `--agent.kappa` | `0.5` | Velocity-correction strength κ in [0, 1] |
| `--agent.rho` | `1.0` | Noise coupling ρ in [0, 1] |
| `--agent.n_step` | `1` | Maximum TD horizon |
| `--agent.ret_agg` | `max` | Twin aggregation for target endpoints and velocities (`max` / `mean` / `min`) |
| `--agent.q_agg` | `max` | Twin aggregation for candidate scores |
| `--agent.extractor` | `pcbf` | `pcbf` (paper), or `mean_crn` (averages `extractor_num_return_samples` shared return noises; ablation only) |
| `--agent.num_samples` | `16` | Candidate actions |
| `--agent.num_flow_steps` | `10` | Euler steps for the actor and return flows |
| `--agent.encoder` | `None` | `impala_small` for pixel-based tasks |
| `--p_aug`, `--frame_stack` | `None` | Image augmentation and frame stacking (pixel-based tasks) |
| `--seed` | `0` | Random seed |
| `--train_steps` | `1000000` | Gradient steps |
| `--eval_interval` / `--eval_episodes` | `100000` / `50` | Evaluation schedule |
| `--save_interval` | `1000000` | Checkpoint interval (0 disables) |
| `--save_dir` / `--wandb_run_group` | `exp/` / `debug` | Output is written to `<save_dir>/<wandb_run_group>/<run_name>/` |
| `--enable_wandb` | `0` | Set to `1` to log to Weights & Biases |

The code defaults for κ and ρ are not the paper values. Use
[scripts/run.sh](scripts/run.sh) or the tables above.

## Tests

The target algebra and the n-step sampler can be checked without a GPU or a dataset:

```bash
python -m unittest discover -s tests -v
```

The tests cover the PCBF identity `λ = κγ`, the equivalence of the two retimed
target forms, the noise correlation ρ, and n-step aggregation at terminals and
timeouts.

## Results

### Return-distribution accuracy

<p align="center">
  <img src="figures/flow_fields.png" width="800">
  <br>
  <em><b>Figure 2.</b> Learned flow fields and generated return distributions. Each panel shows velocity streamlines, sample trajectories from flow time t = 0 to t = 1, and the generated returns (purple) against the reference return law (dashed; OGBench: 10k Monte-Carlo rollouts).</em>
</p>

W₁ distance to the reference return law (lower is better; mean ± s.d. over seeds).
The tuple under each method is (query clock, ρ, κ).

| Environment | BCFM<br>(same-time, 1, 0) | PCBF<br>(same-time, 1, 1) | PCBF, tuned κ<br>(same-time, 1, κ*) | FloQ | Value Flows | **ReBF**<br>(retimed, 0, 1) |
|---|---:|---:|---:|---:|---:|---:|
| Bernoulli | 0.0181 ± .0023 | 0.0493 ± .0022 | 0.0180 ± .0022 | 0.184 ± .001 | 0.122 ± .004 | **0.0151 ± .0017** |
| Solitaire | 0.147 ± .006 | 0.677 ± .046 | 0.154 ± .007 | 1.464 ± .010 | 1.334 ± .010 | **0.0878 ± .0096** |
| Discrete-MC | 0.517 ± .015 | 0.617 ± .016 | 0.493 ± .018 | 1.950 ± .015 | 6.903 ± .013 | **0.298 ± .008** |
| Four-rooms (16-dim SF) | 0.0523 ± .0007 | 0.0410 ± .0010 | 0.0394 ± .0008 | 0.372 ± .001 | 0.241 ± .002 | **0.0282 ± .0009** |
| OGBench pointmaze-teleport | 22.6 ± .3 | 19.5 ± .5 | 19.9 ± .7 | 28.3 ± .4 | 60.4 ± .6 | **14.6 ± 1.0** |

<p align="center">
  <img src="figures/why_rebf.png" width="800">
  <br>
  <em><b>Figure 3.</b> Why ReBF wins. (a) Effect of the correction weight κ: ReBF is best at full correction, while same-time shared-noise PCBF is best near κ = 0. (b) Effect of the noise coupling ρ at κ = 1. (c) Training on Solitaire: decoupling the noise lowers PCBF's final W₁ by 2.7×, and retiming the clock gives a further 2.1×.</em>
</p>

### Offline RL

Success rate (%) for OGBench and normalized score for D4RL Adroit, averaged
over tasks; mean ± s.d. over 8 seeds (4 seeds for pixel-based tasks). Bold: best in the row.

| Domain | IQN | CODAC | FloQ | FQL | IQL | Value Flows | PCBF | **ReBF** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cube-double-play (5 tasks) | 42 ± 8 | 61 ± 6 | 47 ± 14 | 29 ± 6 | 6 ± 2 | 69 ± 4 | 70 ± 7 | **76 ± 6** |
| scene-play (5 tasks) | 40 ± 1 | 55 ± 1 | 58 ± 4 | 56 ± 2 | 28 ± 3 | 59 ± 4 | 58 ± 3 | **60 ± 4** |
| puzzle-4x4-play (5 tasks) | 27 ± 4 | 20 ± 18 | 28 ± 6 | 17 ± 5 | 7 ± 2 | 27 ± 4 | 32 ± 5 | **36 ± 8** |
| cube-triple-play (5 tasks) | 6 ± 0 | 2 ± 1 | 8 ± 3 | 4 ± 2 | 1 ± 1 | **14 ± 3** | 6 ± 3 | 12 ± 4 |
| D4RL Adroit (8 tasks) | 66 ± 5 | 69 ± 1 | 70 ± 3 | **71 ± 4** | 70 | 65 ± 2 | 70 ± 2 | 69 ± 1 |
| visual-antmaze-teleport (5 tasks) | 4 ± 2 | – | – | 5 ± 2 | 6 ± 4 | 13 ± 4 | **14 ± 4** | 13 ± 3 |
| visual-cube-double-play (5 tasks) | 1 ± 0 | – | – | 6 ± 1 | 11 ± 6 | **13 ± 2** | 3 ± 1 | 3 ± 1 |

<details>
<summary><b>Per-task results (click to expand)</b></summary>

(*) marks the task used for hyperparameter tuning in each domain. Task names
are abbreviated: the full OGBench id is `<domain>-singletask-<task>-v0`.

| Task | IQN | CODAC | FloQ | FQL | IQL | Value Flows | PCBF | ReBF |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cube-double-play task1 | 70 ± 14 | 80 ± 11 | 50 ± 24 | 61 ± 9 | 27 ± 5 | 97 ± 1 | 92 ± 5 | 97 ± 3 |
| cube-double-play task2 (*) | 24 ± 9 | 63 ± 4 | 72 ± 15 | 36 ± 6 | 1 ± 1 | 76 ± 7 | 84 ± 8 | 82 ± 9 |
| cube-double-play task3 | 25 ± 6 | 66 ± 9 | 57 ± 14 | 22 ± 5 | 0 ± 0 | 73 ± 4 | 80 ± 7 | 93 ± 2 |
| cube-double-play task4 | 10 ± 1 | 13 ± 2 | 8 ± 4 | 5 ± 2 | 0 ± 0 | 30 ± 5 | 29 ± 5 | 25 ± 6 |
| cube-double-play task5 | 81 ± 8 | 82 ± 4 | 50 ± 11 | 19 ± 10 | 4 ± 3 | 69 ± 5 | 65 ± 8 | 83 ± 8 |
| scene-play task1 | 100 ± 0 | 99 ± 0 | 100 ± 1 | 100 ± 0 | 94 ± 3 | 99 ± 0 | 100 ± 0 | 100 ± 0 |
| scene-play task2 (*) | 1 ± 0 | 85 ± 4 | 83 ± 10 | 76 ± 9 | 12 ± 3 | 97 ± 1 | 86 ± 11 | 94 ± 9 |
| scene-play task3 | 94 ± 2 | 90 ± 3 | 98 ± 2 | 98 ± 1 | 32 ± 7 | 94 ± 2 | 99 ± 1 | 99 ± 1 |
| scene-play task4 | 3 ± 1 | 0 ± 0 | 9 ± 7 | 5 ± 1 | 0 ± 1 | 7 ± 17 | 3 ± 3 | 9 ± 11 |
| scene-play task5 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| puzzle-4x4-play task1 | 41 ± 2 | 37 ± 32 | 47 ± 7 | 34 ± 8 | 12 ± 2 | 36 ± 3 | 39 ± 6 | 46 ± 13 |
| puzzle-4x4-play task2 | 12 ± 4 | 10 ± 10 | 21 ± 6 | 16 ± 5 | 7 ± 4 | 27 ± 5 | 28 ± 4 | 29 ± 3 |
| puzzle-4x4-play task3 | 45 ± 7 | 33 ± 29 | 36 ± 5 | 18 ± 5 | 9 ± 3 | 30 ± 4 | 38 ± 6 | 45 ± 10 |
| puzzle-4x4-play task4 (*) | 23 ± 2 | 12 ± 10 | 19 ± 5 | 11 ± 3 | 5 ± 2 | 28 ± 5 | 35 ± 5 | 43 ± 8 |
| puzzle-4x4-play task5 | 16 ± 6 | 10 ± 8 | 16 ± 7 | 7 ± 3 | 4 ± 1 | 13 ± 2 | 18 ± 6 | 15 ± 4 |
| cube-triple-play task1 (*) | 29 ± 2 | 9 ± 5 | 32 ± 13 | 20 ± 6 | 4 ± 4 | 59 ± 12 | 25 ± 9 | 55 ± 15 |
| cube-triple-play task2 | 0 ± 0 | 1 ± 0 | 0 ± 0 | 1 ± 2 | 0 ± 0 | 0 ± 0 | 0 ± 1 | 0 ± 0 |
| cube-triple-play task3 | 1 ± 0 | 0 ± 0 | 7 ± 3 | 0 ± 0 | 0 ± 0 | 7 ± 3 | 3 ± 1 | 6 ± 3 |
| cube-triple-play task4 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 1 | 0 ± 0 |
| cube-triple-play task5 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 1 ± 1 | 2 ± 1 | 0 ± 1 | 0 ± 0 |
| pen-cloned-v1 | 80 ± 11 | 76 ± 2 | 72 ± 5 | 74 ± 11 | 83 | 73 ± 5 | 78 ± 5 | 77 ± 3 |
| pen-expert-v1 | 118 ± 19 | 136 ± 2 | 140 ± 8 | 142 ± 6 | 128 | 117 ± 3 | 137 ± 4 | 129 ± 5 |
| door-cloned-v1 | 0 ± 0 | 0 ± 0 | 3 ± 2 | 2 ± 1 | 3 | 0 ± 0 | 1 ± 0 | 1 ± 0 |
| door-expert-v1 | 105 ± 0 | 104 ± 0 | 104 ± 0 | 104 ± 1 | 107 | 104 ± 1 | 106 ± 0 | 106 ± 0 |
| hammer-cloned-v1 | 0 ± 0 | 6 ± 0 | 10 ± 8 | 11 ± 9 | 2 | 1 ± 0 | 2 ± 1 | 2 ± 0 |
| hammer-expert-v1 | 121 ± 7 | 126 ± 1 | 125 ± 2 | 125 ± 3 | 129 | 125 ± 5 | 126 ± 2 | 126 ± 2 |
| relocate-cloned-v1 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 2 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| relocate-expert-v1 | 103 ± 0 | 103 ± 2 | 108 ± 2 | 107 ± 1 | 106 | 102 ± 2 | 109 ± 1 | 108 ± 1 |
| visual-antmaze-teleport task1 (*) | 2 ± 1 | – | – | 2 ± 1 | 5 ± 2 | 10 ± 4 | 8 ± 2 | 9 ± 3 |
| visual-antmaze-teleport task2 | 7 ± 3 | – | – | 6 ± 1 | 10 ± 2 | 17 ± 5 | 19 ± 4 | 19 ± 4 |
| visual-antmaze-teleport task3 | 6 ± 4 | – | – | 9 ± 4 | 7 ± 7 | 16 ± 3 | 18 ± 4 | 16 ± 2 |
| visual-antmaze-teleport task4 | 4 ± 2 | – | – | 9 ± 1 | 4 ± 6 | 16 ± 5 | 18 ± 5 | 15 ± 4 |
| visual-antmaze-teleport task5 | 2 ± 1 | – | – | 1 ± 1 | 2 ± 1 | 8 ± 2 | 8 ± 3 | 7 ± 2 |
| visual-cube-double-play task1 (*) | 4 ± 1 | – | – | 23 ± 4 | 34 ± 23 | 35 ± 2 | 10 ± 3 | 11 ± 4 |
| visual-cube-double-play task2 | 0 ± 0 | – | – | 0 ± 0 | 3 ± 1 | 4 ± 2 | 0 ± 0 | 1 ± 1 |
| visual-cube-double-play task3 | 0 ± 0 | – | – | 0 ± 0 | 7 ± 4 | 11 ± 2 | 0 ± 0 | 1 ± 1 |
| visual-cube-double-play task4 | 0 ± 0 | – | – | 4 ± 2 | 2 ± 1 | 2 ± 1 | 0 ± 0 | 0 ± 0 |
| visual-cube-double-play task5 | 1 ± 1 | – | – | 4 ± 1 | 11 ± 2 | 13 ± 3 | 3 ± 1 | 3 ± 1 |

</details>

### Where accurate return laws help control

In these evaluations ReBF and PCBF share the data, actor, candidate actions, and extractor.

- **Long-horizon navigation.** With the expected-return extractor, ReBF raises
  the average success rate over PCBF from 30.0% to 35.4% on antmaze-teleport
  and from 13.4% to 20.8% on humanoidmaze-medium. When actions are chosen by
  CVaR₀.₁, PCBF drops to 8.5% and 10.6%, while ReBF keeps 31.7% and 18.4%.
- **Risk-sensitive control (Stochastic-D4RL, CVaR₀.₁ extractor).** ReBF has a
  lower W₁ and a higher CVaR₀.₁ return than PCBF on all six datasets. On Hopper
  and Walker2d medium-replay it reaches CVaR returns of 1029 and 1170 with fall
  rates of 0.03 and 0.05, versus −15 and 110 with fall rates of 0.85 and 0.29
  for PCBF.
- **Limited data (25% of each dataset).** ReBF raises the average success rate
  from 7.2% to 14.4% on cube-double and from 16.8% to 28.4% on puzzle-4x4.
- **Retiming ablation.** With ρ = 0 and everything else fixed, removing the
  retimed clock lowers the cube-double average from 76% to 63% (γ = 0.995).

## Repository Structure

```
retimed-bellman-flows/
├── main.py                 # Training and evaluation entry point (OGBench / D4RL Adroit)
├── render_demo.py          # Roll out a checkpoint and save a demo GIF
├── agents/
│   ├── __init__.py         # Agent registry
│   └── rebf.py             # ReBF agent: critic target, actor, policy extractor
├── envs/
│   ├── env_utils.py        # OGBench environments, frame stacking, episode stats
│   └── d4rl_utils.py       # D4RL Adroit loading (lazy import)
├── utils/
│   ├── datasets.py         # Dataset sampling, augmentation, n-step batches
│   ├── nstep.py            # Episode-safe n-step returns (NumPy)
│   ├── encoders.py         # IMPALA visual encoder
│   ├── evaluation.py       # Evaluation rollouts
│   ├── flax_utils.py       # TrainState, checkpoint save / restore
│   ├── log_utils.py        # CSV and W&B logging
│   └── networks.py         # ValueVectorField, ActorVectorField
├── scripts/run.sh          # Paper hyperparameters, task x seed launcher
├── tests/                  # Target-algebra and n-step unit tests
├── figures/                # Figures used in this README
└── requirements.txt
```

## Citation

```bibtex
@inproceedings{xu2027retimed,
  title={Retimed Bellman Flows: Escaping the Impossible Triangle of Velocity Bootstrapping},
  author={Xu, Boyang and Chen, Shengzhe and Yan, Hao},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

## Acknowledgements

This codebase is built on [PCBF](https://github.com/BoyangASU/path-coupled-bellman-flows),
which builds on [FQL](https://github.com/seohongpark/fql) and
[Value Flows](https://github.com/chongyi-zheng/value-flows). We thank Research
Computing at Arizona State University for providing A100 GPU resources on the
Sol supercomputer.
