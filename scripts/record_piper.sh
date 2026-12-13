#!/usr/bin/env bash
# Record Piper's external leader/follower setup with one shared primary camera.
set -euo pipefail

usage() {
  echo "Usage: bash scripts/record_piper.sh [--dual] OUTPUT_ROOT TASK_ID 'instruction' [EPISODES=3] [CAMERA_INDEX=12]"
  echo "Single: PIPER_CAN=can0     Dual: PIPER_LEFT_CAN=can0 PIPER_RIGHT_CAN=can1"
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  --dual)
    shift
    left=${PIPER_LEFT_CAN-can0}
    right=${PIPER_RIGHT_CAN-can1}
    if [[ -z "$left" || -z "$right" || "$left" == "$right" || "$left$right" =~ [[:space:]] ]]; then
      echo "Set PIPER_LEFT_CAN and PIPER_RIGHT_CAN to distinct CAN interfaces" >&2
      exit 2
    fi
    robot=(--robot.type=bi_piper --robot.left_can_name="$left" --robot.right_can_name="$right")
    ;;
  -*) usage >&2; exit 2 ;;
  *) robot=(--robot.type=piper --robot.can_name="${PIPER_CAN:-can0}") ;;
esac
if [[ $# -lt 3 || $# -gt 5 ]]; then
  usage >&2
  exit 2
fi
[[ "$2" =~ ^[a-zA-Z0-9_-]+$ && -n "$3" ]] || { echo "Invalid task id or instruction" >&2; exit 2; }
episodes=${4:-3}
camera=${5:-12}
[[ "$episodes" =~ ^[1-9][0-9]*$ && "$camera" =~ ^[0-9]+$ ]] || exit 2
[[ ! -e "$1" ]] || { echo "Use a fresh recording root" >&2; exit 2; }
exec lerobot-record \
  "${robot[@]}" \
  --robot.use_external_commands=true --robot.record_external_actions=true \
  --robot.cameras="{primary: {type: opencv, index_or_path: $camera, fps: 30, width: 640, height: 480}}" \
  --dataset.repo_id="piper/$2" --dataset.root="$1" --dataset.single_task="$3" \
  --dataset.fps=30 --dataset.num_episodes="$episodes" \
  --dataset.episode_time_s=60 --dataset.reset_time_s=8 \
  --dataset.video=true --dataset.streaming_encoding=true --dataset.encoder_threads=2 \
  --dataset.push_to_hub=false --display_data=true --resume=false
