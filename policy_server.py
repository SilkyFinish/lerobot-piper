#!/usr/bin/env python3
"""
LeRobot Policy Server — 兼容 ACT / Diffusion / SmolVLA / PI0 / VQBeT 等策略的 HTTP 推理服务。

用法:
    # 从本地 checkpoint 加载 ACT 策略
    python policy_server.py --pretrained_path outputs/train/act_libero/checkpoints/last/pretrained_model

    # 从 HuggingFace Hub 加载 Diffusion Policy
    python policy_server.py --pretrained_path lerobot/diffusion_pusht

    # 指定 device / port
    python policy_server.py --pretrained_path <path> --device cuda:1 --port 9000

    # 使用 torch.compile 加速
    python policy_server.py --pretrained_path <path> --compile

遵循 POLICY_SERVER.md 中定义的 HTTP API 规范:
    GET  /info     → 模型元信息
    POST /predict  → 批量推理
    POST /reset    → Episode 重置通知
"""

from __future__ import annotations

import argparse
import base64
import gc
import io
import logging
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel


def _unraisablehook(hook_args: sys.UnraisableHookArgs) -> None:
    """忽略 Python 3.12 + multiprocess 退出时的 ResourceTracker.__del__ 异常（无害）。"""
    if hook_args.exc_type is AttributeError and "_recursion_count" in str(hook_args.exc_value):
        return
    sys.__unraisablehook__(hook_args)


sys.unraisablehook = _unraisablehook

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Global state — populated during lifespan
# ---------------------------------------------------------------------------
POLICY = None
PREPROCESSOR = None
POSTPROCESSOR = None
CONFIG = None
ARGS = None

ACTION_DIM: int = 0
ACTION_HORIZON: int = 0


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    type: str = "state"
    num_envs: int = 1
    state: list[list[float]] | None = None
    proprioception: dict[str, list] | None = None
    images: dict[str, list[str]] | None = None
    task_description: str | None = None
    step_ids: list[int] | None = None


class ResetRequest(BaseModel):
    env_ids: list[int] = []


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def decode_image(b64_str: str) -> np.ndarray:
    """base64 JPEG → RGB uint8 ndarray (H, W, 3)."""
    from PIL import Image
    return np.array(
        Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB"),
        dtype=np.uint8,
    )


def image_to_tensor(img_np: np.ndarray) -> torch.Tensor:
    """(H, W, 3) uint8 → (C, H, W) float32 in [0, 1]."""
    return torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0


# ---------------------------------------------------------------------------
# Batch builders — 输出格式与 env preprocess_observation 一致:
#   images: (N, C, H, W) float32 [0,1]
#   state:  (N, state_dim) float32
# preprocessor pipeline 负责后续的 normalization / device transfer
# ---------------------------------------------------------------------------
def _resolve_image_key(cam_name: str, image_keys: list[str]) -> str:
    """将客户端的 camera name 映射到 policy config 里的 image feature key。"""
    for ik in image_keys:
        if ik.endswith(cam_name) or cam_name in ik:
            return ik
    return f"observation.images.{cam_name}"


def build_batch_from_state(
    request: PredictRequest,
) -> dict[str, torch.Tensor | str]:
    """State-only 模式 (RL 策略) — flat state vector → (N, state_dim)。"""
    states = torch.tensor(request.state, dtype=torch.float32)
    batch: dict[str, torch.Tensor | str] = {"observation.state": states}
    task_str = request.task_description if request.task_description else ""
    batch["task"] = [task_str] * request.num_envs
    return batch


def build_batch_from_vla(
    request: PredictRequest,
    image_keys: list[str],
) -> dict[str, torch.Tensor | str]:
    """VLA / image-based 模式 — images + proprio → batch dict。"""
    batch: dict[str, torch.Tensor | str] = {}

    if request.images:
        for cam_name, b64_list in request.images.items():
            policy_key = _resolve_image_key(cam_name, image_keys)
            imgs = torch.stack([image_to_tensor(decode_image(b)) for b in b64_list])
            batch[policy_key] = imgs  # (N, C, H, W)

    if request.proprioception:
        parts = []
        for key in sorted(request.proprioception.keys()):
            arr = torch.tensor(request.proprioception[key], dtype=torch.float32)
            if arr.dim() == 1:
                arr = arr.unsqueeze(-1)
            parts.append(arr)
        batch["observation.state"] = torch.cat(parts, dim=-1)  # (N, state_dim)
    elif request.state is not None:
        batch["observation.state"] = torch.tensor(request.state, dtype=torch.float32)

    task_str = request.task_description if request.task_description else ""
    batch["task"] = [task_str] * request.num_envs

    return batch


# ---------------------------------------------------------------------------
# Load policy
# ---------------------------------------------------------------------------
def load_policy(args):
    """
    使用 LeRobot 的标准 factory 加载任意策略。
    自动推断策略类型 (ACT / Diffusion / SmolVLA / PI0 / ...) 并加载权重 + processors。
    """
    global POLICY, PREPROCESSOR, POSTPROCESSOR, CONFIG
    global ACTION_DIM, ACTION_HORIZON

    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors

    pretrained_path = args.pretrained_path
    device = args.device

    logger.info(f"Loading config from: {pretrained_path}")
    config = PreTrainedConfig.from_pretrained(pretrained_path)

    if device:
        config.device = device
    logger.info(f"Policy type: {config.type}, device: {config.device}")

    policy_cls = get_policy_class(config.type)
    logger.info(f"Policy class: {policy_cls.__name__}")

    logger.info("Loading model weights...")
    policy = policy_cls.from_pretrained(pretrained_path, config=config)
    policy.to(config.device)
    policy.eval()

    if args.compile:
        logger.info("Compiling policy with torch.compile...")
        policy = torch.compile(policy, mode="reduce-overhead")

    logger.info("Loading preprocessor / postprocessor...")
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=config,
        pretrained_path=pretrained_path,
        preprocessor_overrides={
            "device_processor": {"device": str(config.device)},
        },
        postprocessor_overrides={
            "device_processor": {"device": "cpu"},
        },
    )

    action_ft = config.action_feature
    ACTION_DIM = action_ft.shape[0] if action_ft else 0
    if ACTION_DIM == 0:
        logger.warning("Could not determine action_dim from config")

    ACTION_HORIZON = _get_action_horizon(config)
    CONFIG = config
    POLICY = policy
    PREPROCESSOR = preprocessor
    POSTPROCESSOR = postprocessor

    logger.info(f"Loaded — type={config.type}  action_dim={ACTION_DIM}  action_horizon={ACTION_HORIZON}")


def _get_action_horizon(config) -> int:
    """从不同策略 config 中提取 action horizon (chunk_size / horizon / n_action_steps)。"""
    if hasattr(config, "chunk_size"):
        return config.chunk_size
    if hasattr(config, "horizon"):
        return config.horizon
    if hasattr(config, "n_action_steps"):
        return config.n_action_steps
    return 1


# ---------------------------------------------------------------------------
# Inference — 策略类型感知的 action chunk 推理
# ---------------------------------------------------------------------------
def _prepare_diffusion_queues(batch: dict[str, torch.Tensor]):
    """
    DiffusionPolicy.predict_action_chunk 从内部 queues 读取观测。
    调用前需要先 populate queues，逻辑与 select_action 相同。
    """
    from lerobot.policies.utils import populate_queues
    from lerobot.utils.constants import OBS_IMAGES

    if CONFIG.image_features:
        batch = dict(batch)
        batch[OBS_IMAGES] = torch.stack(
            [batch[key] for key in CONFIG.image_features], dim=-4
        )
    POLICY._queues = populate_queues(POLICY._queues, batch)
    return batch


@torch.no_grad()
def run_inference(request: PredictRequest) -> np.ndarray:
    """
    执行推理并返回 (N, H, action_dim) ndarray。

    不同策略的处理差异:
      - ACT: predict_action_chunk 直接接受 batch，无 queue 依赖
      - Diffusion: 需要先 populate observation queues
      - SmolVLA / PI0: predict_action_chunk 内部处理 queue
    """
    image_keys = list(CONFIG.image_features.keys()) if CONFIG.image_features else []

    # 1) 构建原始 batch — 格式与 env preprocess_observation 输出一致
    if request.type == "state" and not request.images:
        raw_batch = build_batch_from_state(request)
    else:
        raw_batch = build_batch_from_vla(request, image_keys)

    # 2) preprocessor: normalization + device transfer
    batch = PREPROCESSOR(raw_batch) if PREPROCESSOR else raw_batch

    # 3) 策略类型感知的推理
    policy_type = CONFIG.type
    if policy_type == "diffusion":
        batch = _prepare_diffusion_queues(batch)

    actions = POLICY.predict_action_chunk(batch)

    # 4) postprocessor: unnormalize + to cpu
    if POSTPROCESSOR:
        actions = POSTPROCESSOR(actions)
    actions_np = actions.cpu().numpy()

    if actions_np.ndim == 2:
        actions_np = actions_np[:, np.newaxis, :]

    H = min(actions_np.shape[1], ACTION_HORIZON)
    return actions_np[:, :H, :]


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    load_policy(ARGS)
    try:
        yield
    finally:
        # 显式释放策略与 pre/post-processor，改善关闭顺序，
        # 减少 Python 3.12 + multiprocess 退出时的 ResourceTracker.__del__ 异常
        global POLICY, PREPROCESSOR, POSTPROCESSOR
        POLICY = None
        PREPROCESSOR = None
        POSTPROCESSOR = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()


app = FastAPI(title="LeRobot Policy Server", lifespan=lifespan)


@app.get("/info")
def info():
    resp = {
        "action_dim": ACTION_DIM,
        "action_horizon": ACTION_HORIZON,
        "model_name": CONFIG.type,
    }
    if hasattr(CONFIG, "repo_id") and CONFIG.repo_id:
        resp["model_name"] = CONFIG.repo_id
    return resp


@app.post("/predict")
async def predict(request: PredictRequest):
    t0 = time.monotonic()
    POLICY.reset()
    actions_np = run_inference(request)
    latency = round(time.monotonic() - t0, 4)
    return {
        "actions": actions_np.tolist(),
        "latency_s": latency,
    }


@app.post("/reset")
async def reset(request: ResetRequest):
    if POLICY is not None:
        POLICY.reset()
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    parser = argparse.ArgumentParser(
        description="LeRobot Policy Server — 将任意 LeRobot 策略暴露为 HTTP 推理服务",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
示例:
  python policy_server.py --pretrained_path lerobot/diffusion_pusht
  python policy_server.py --pretrained_path ./checkpoints/act_libero/pretrained_model --device cuda:0 --port 9000
  python policy_server.py --pretrained_path lerobot/smolvla_base --compile
""",
    )
    parser.add_argument(
        "--pretrained_path", type=str, required=True,
        help="HuggingFace repo id 或本地 checkpoint 路径 (含 config.json + model.safetensors)",
    )
    parser.add_argument(
        "--device", type=str, default=None,
        help="推理设备, 如 cuda / cuda:0 / cpu (默认自动选择)",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="绑定地址 (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="绑定端口 (default: 8000)")
    parser.add_argument("--compile", action="store_true", help="使用 torch.compile 加速推理")
    return parser.parse_args()


if __name__ == "__main__":
    ARGS = parse_args()
    uvicorn.run(app, host=ARGS.host, port=ARGS.port)
