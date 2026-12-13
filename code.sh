lerobot-train \
  --dataset.repo_id=conveyor3 \
  --policy.type=act \
  --output_dir=outputs/train/conveyor_act \
  --job_name=conveyor_act \
  --policy.device=cuda \
  --wandb.enable=true \
  --seed=42 \
  --batch_size=32 \
  --policy.chunk_size=16 \
  --policy.n_action_steps=16 \
  --policy.n_obs_steps=1 \
  --policy.push_to_hub=false


lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=conveyor1 \
  --batch_size=16 \
  --steps=60000 \
  --policy.chunk_size=16 \
  --policy.n_action_steps=16 \
  --policy.normalization_mapping='{"STATE": "QUANTILES", "ACTION": "QUANTILES"}' \
  --rename_map='{"observation.images.fixed_cam": "observation.images.camera1", "observation.images.wrist_cam": "observation.images.camera2"}' \
  --output_dir=outputs/train/conveyor_smolvla \
  --job_name=conveyor_smolvla \
  --policy.device=cuda \
  --wandb.enable=true \
  --policy.push_to_hub=false



  # 主从遥操作采集：LeRobot 不发机械臂控制命令
lerobot-record \
    --robot.type=piper \
    --robot.can_name=can0 \
    --robot.use_external_commands=true \
    --dataset.repo_id=cyx/course_0616 \
    --dataset.single_task="place the tape in the plate" \
    --dataset.fps=30 \
    --dataset.num_episodes=100 \
    --dataset.episode_time_s=60 \
    --dataset.reset_time_s=8 \
    --dataset.video=true \
    --dataset.streaming_encoding=true \
    --dataset.encoder_threads=2 \
    --dataset.push_to_hub=false \
    --display_data=true \
    --resume=true


  # 模型推理控制 Piper
lerobot-record \
    --robot.type=piper \
    --robot.can_name=can0 \
    --robot.use_external_commands=false \
    --policy.path=outputs/train/course_test_act/checkpoints/015000/pretrained_model \
    --dataset.repo_id=cyx/eval_course_test\
    --dataset.single_task="place the tape in the plate" \
    --dataset.fps=30 \
    --dataset.num_episodes=100 \
    --dataset.episode_time_s=60 \
    --dataset.reset_time_s=8 \
    --dataset.push_to_hub=false \
    --display_data=true

