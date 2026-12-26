#!/usr/bin/env bash
# Launch ReBF with the paper hyperparameters for one domain, looping over tasks and seeds.
#
#   bash scripts/run.sh <domain>
#
# Domains (5 tasks each unless noted):
#   cube-double  cube-triple  puzzle-4x4  scene
#   visual-cube-double  visual-antmaze-teleport
#   pen-cloned  door-cloned  hammer-cloned  relocate-cloned      (D4RL Adroit, 1 task)
#   pen-expert  door-expert  hammer-expert  relocate-expert      (D4RL Adroit, 1 task)
#
# Environment variables (all optional):
#   TASKS="1 2 3 4 5"      OGBench tasks to run (ignored for Adroit)
#   SEEDS="0 1 2 3 4 5 6 7"
#   MODE=full|smoke         smoke = 1K steps, 2 eval episodes (checks the install)
#   SAVE_DIR=exp/           output root
#   PYTHON=python
#   Extra arguments after <domain> are passed to main.py unchanged, e.g.
#   bash scripts/run.sh cube-double --enable_wandb=1
set -euo pipefail

DOMAIN="${1:?usage: bash scripts/run.sh <domain> [extra main.py flags]}"
shift
EXTRA=("$@")

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

TASKS="${TASKS:-1 2 3 4 5}"
SEEDS="${SEEDS:-0 1 2 3 4 5 6 7}"
MODE="${MODE:-full}"
SAVE_DIR="${SAVE_DIR:-exp/}"
PYTHON="${PYTHON:-python}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

# ---------------------------------------------------------------------------
# Paper hyperparameters.  Every run uses query=retimed, n_step=1 and the PCBF
# policy extractor (K=16 candidates, 10 Euler steps).
#   GAMMA  discount        KAPPA  velocity-correction strength
#   RHO    noise coupling  AGG    twin aggregation (ret_agg = q_agg)
# ---------------------------------------------------------------------------
VISUAL=()
ADROIT=0
case "${DOMAIN}" in
  cube-double)             ENV="cube-double-play-singletask-task%s-v0";             GAMMA=0.995; KAPPA=0.9; RHO=0.0; AGG=max  ;;
  cube-triple)             ENV="cube-triple-play-singletask-task%s-v0";             GAMMA=0.995; KAPPA=0.6; RHO=0.0; AGG=mean ;;
  puzzle-4x4)              ENV="puzzle-4x4-play-singletask-task%s-v0";              GAMMA=0.99;  KAPPA=0.9; RHO=1.0; AGG=mean ;;
  scene)                   ENV="scene-play-singletask-task%s-v0";                   GAMMA=0.99;  KAPPA=0.0; RHO=0.0; AGG=mean ;;
  visual-cube-double)      ENV="visual-cube-double-play-singletask-task%s-v0";      GAMMA=0.995; KAPPA=0.9; RHO=1.0; AGG=mean
                           VISUAL=(--agent.encoder=impala_small --p_aug=0.5 --frame_stack=3) ;;
  visual-antmaze-teleport) ENV="visual-antmaze-teleport-navigate-singletask-task%s-v0"; GAMMA=0.99; KAPPA=0.6; RHO=1.0; AGG=mean
                           VISUAL=(--agent.encoder=impala_small --p_aug=0.5 --frame_stack=3) ;;
  pen-cloned)              ENV="pen-cloned-v1";      GAMMA=0.99; KAPPA=0.1; RHO=1.0; AGG=mean; ADROIT=1 ;;
  door-cloned)             ENV="door-cloned-v1";     GAMMA=0.99; KAPPA=0.8; RHO=0.0; AGG=mean; ADROIT=1 ;;
  hammer-cloned)           ENV="hammer-cloned-v1";   GAMMA=0.99; KAPPA=0.7; RHO=0.0; AGG=mean; ADROIT=1 ;;
  relocate-cloned)         ENV="relocate-cloned-v1"; GAMMA=0.99; KAPPA=0.1; RHO=0.0; AGG=mean; ADROIT=1 ;;
  pen-expert)              ENV="pen-expert-v1";      GAMMA=0.99; KAPPA=0.5; RHO=0.0; AGG=mean; ADROIT=1 ;;
  door-expert)             ENV="door-expert-v1";     GAMMA=0.99; KAPPA=0.5; RHO=0.0; AGG=mean; ADROIT=1 ;;
  hammer-expert)           ENV="hammer-expert-v1";   GAMMA=0.99; KAPPA=0.7; RHO=0.0; AGG=mean; ADROIT=1 ;;
  relocate-expert)         ENV="relocate-expert-v1"; GAMMA=0.99; KAPPA=0.0; RHO=1.0; AGG=mean; ADROIT=1 ;;
  *) echo "Unknown domain: ${DOMAIN}" >&2; exit 2 ;;
esac

case "${MODE}" in
  full)  BUDGET=(--train_steps=1000000 --log_interval=5000 --eval_interval=100000 --eval_episodes=50 --save_interval=1000000) ;;
  smoke) BUDGET=(--train_steps=1000 --log_interval=100 --eval_interval=1000 --eval_episodes=2 --save_interval=0) ;;
  *) echo "MODE must be full or smoke" >&2; exit 2 ;;
esac

[[ "${ADROIT}" == 1 ]] && TASKS="-"

for TASK in ${TASKS}; do
  if [[ "${ADROIT}" == 1 ]]; then
    ENV_NAME="${ENV}"; GROUP="${DOMAIN}"
  else
    ENV_NAME="$(printf "${ENV}" "${TASK}")"; GROUP="${DOMAIN}_task${TASK}"
  fi
  for SEED in ${SEEDS}; do
    echo "=== ${ENV_NAME}  seed=${SEED}  gamma=${GAMMA} kappa=${KAPPA} rho=${RHO} agg=${AGG} (${MODE})"
    "${PYTHON}" -u main.py \
      --env_name="${ENV_NAME}" \
      --agent.discount="${GAMMA}" \
      --agent.query=retimed \
      --agent.kappa="${KAPPA}" \
      --agent.rho="${RHO}" \
      --agent.n_step=1 \
      --agent.extractor=pcbf \
      --agent.ret_agg="${AGG}" --agent.q_agg="${AGG}" \
      "${VISUAL[@]}" \
      "${BUDGET[@]}" \
      --seed="${SEED}" \
      --save_dir="${SAVE_DIR}" \
      --wandb_run_group="${GROUP}" \
      "${EXTRA[@]}"
  done
done
