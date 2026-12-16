"""Loopback client for jepa_mem-a1008's single-head v4_moe_bert WebSocket service."""

from uuid import uuid4

import cv2
import msgpack
import numpy as np
from websockets.protocol import State
from websockets.sync.client import connect

MODEL = "v4_moe_bert"
PROTOCOL = "rmbench_memory_v0"
STRIDE = 4
EXECUTE = 16
HORIZON = 32
CONTRACT = "aloha_absolute_joint_14"
SCHEMA = {
    "model_version": MODEL,
    "schema_version": 8,
    "cameras": ["cam_head"],
    "source_image_shape": [240, 320, 3],
    "observation_offsets": [-4, 0],
    "history_interval_steps": STRIDE,
    "execution_interval_steps": EXECUTE,
    "raw_state_dim": 14,
    "action_dim": 14,
    "action_horizon": HORIZON,
    "action_contract": CONTRACT,
    "gripper_indices": [6, 13],
    "gripper_open_value": 1,
    "action_label_shift": 0,
    "text_dim": 768,
    "text_length": 128,
}


def _array(value):
    # OpenPI's msgpack wire format. Its client package pins NumPy 1.x.
    if not isinstance(value, np.ndarray) or value.dtype not in (np.uint8, np.float32):
        raise TypeError("Expected a uint8 or float32 observation")
    return {b"__ndarray__": True, b"shape": value.shape, b"dtype": value.dtype.str, b"data": value.tobytes()}


def _decode(obj):
    if b"__ndarray__" not in obj:
        return obj
    if obj[b"dtype"] != "<f4" or obj[b"shape"] != [HORIZON, 14]:
        raise ValueError("Expected float32 actions [32,14]")
    return np.frombuffer(obj[b"data"], dtype="<f4").reshape(HORIZON, 14)


def check_actions(actions, gripper_unit="binary"):
    if (
        not isinstance(actions, np.ndarray)
        or actions.shape != (HORIZON, 14)
        or actions.dtype != np.float32
        or not np.isfinite(actions).all()
    ):
        raise ValueError("策略必须返回有限的 float32[32,14]")
    grips = actions[:, [6, 13]]
    if gripper_unit not in ("mm", "binary"):
        raise ValueError("未知夹爪单位")
    limit = 85 if gripper_unit == "mm" else 1
    if np.any((grips < 0) | (grips > limit)):
        raise ValueError(f"夹爪预测超出 [0,{limit}] {gripper_unit}")
    return actions


def observation(step, rgb, state, previous):
    """Match piper_rmbench export; the server performs 224px transform and normalization."""
    if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected 640×480 RGB uint8")
    if state.shape != (14,) or state.dtype != np.float32 or not np.isfinite(state).all():
        raise ValueError("Expected a finite raw 14D state")
    if step % STRIDE or (step == 0) != (previous is None):
        raise ValueError("Invalid observation grid")
    current = cv2.resize(rgb, (320, 240), interpolation=cv2.INTER_AREA)
    block = {
        "block_id": step // STRIDE,
        "end_step": step,
        "frame_indices": [max(0, step - STRIDE), step],
        "images": {"cam_head": np.stack([current if previous is None else previous, current])},
        "state": state.copy(),
    }
    return block, current


class PolicyClient:
    """One connection and one episode. Fail closed on lost or ambiguous acknowledgements."""

    def __init__(self, port, timeout=5.0):
        self.port = port
        self.gripper_unit = "binary"
        self.timeout = timeout
        self.ws = None
        self.sid = uuid4().hex
        self.sequence = self.revision = 0
        self.last = -1

    @property
    def connected(self):
        return self.ws is not None and self.ws.state is State.OPEN

    def _recv(self):
        data = self.ws.recv(timeout=self.timeout)
        if isinstance(data, str):
            raise RuntimeError(data[:400])
        return msgpack.unpackb(data, object_hook=_decode)

    def _request(self, op, **fields):
        self.sequence += 1
        req = dict(op=op, session_id=self.sid, request_id=str(self.sequence), **fields)
        self.ws.send(msgpack.packb(req, default=_array))
        reply = self._recv()
        if not reply.get("ok") or reply.get("session_id") != self.sid or reply.get("episode_id") != self.sid:
            raise RuntimeError(f"{op} 失败或会话不匹配 {reply.get('error', '')}")
        revision = self.revision + int(op == "append")
        last = fields["blocks"][-1]["block_id"] if op == "append" else self.last
        if reply.get("cache_revision") != revision or reply.get("last_block_id") != last:
            raise RuntimeError("推理服务历史版本或观测序号不匹配")
        self.revision, self.last = revision, last
        return reply

    def start(self, task, steps):
        self.ws = connect(
            f"ws://127.0.0.1:{self.port}",
            compression=None,
            proxy=None,
            max_size=1024**2,
            open_timeout=self.timeout,
            close_timeout=0.3,
        )
        try:
            meta = self._recv()
            schema = meta["memory_schema"]
            if (
                meta.get("protocol") != PROTOCOL
                or meta.get("policy_arch") != "full_history"
                or meta.get("model_version") != MODEL
                or meta.get("action_contract") != CONTRACT
            ):
                raise ValueError("需要单俯视 v4_moe_bert 服务，不能混用其他策略")
            self.gripper_unit = schema.get("gripper_unit", "binary")
            if (
                self.gripper_unit not in ("binary", "mm")
                or meta.get("gripper_unit", self.gripper_unit) != self.gripper_unit
            ):
                raise ValueError("模型夹爪单位未知或不一致")
            for key, expected in SCHEMA.items():
                if key == "gripper_open_value" and self.gripper_unit == "mm":
                    continue
                if schema.get(key) != expected:
                    raise ValueError(f"模型输入输出不匹配 {key}={schema.get(key)}")
            needed = ((steps - 1) // EXECUTE) * (EXECUTE // STRIDE) + 1
            if meta["max_history_blocks"] < needed:
                raise ValueError(
                    f"本轮需要 --max-history-blocks 至少 {needed}，当前为 {meta['max_history_blocks']}"
                )
            reply = self._request(
                "reset", episode_id=self.sid, instruction=task, protocol=PROTOCOL, sampling_config=schema
            )
            if reply.get("protocol") != PROTOCOL or reply.get("memory_schema") != schema:
                raise ValueError("重置后模型配置发生变化")
        except BaseException:
            self.ws.close()
            self.ws = None
            raise

    def plan(self, blocks, step):
        if step % EXECUTE or [b["block_id"] for b in blocks] != list(
            range(self.last + 1, step // STRIDE + 1)
        ):
            raise ValueError("观测历史不连续")
        self._request("append", base_revision=self.revision, blocks=blocks)
        reply = self._request("infer", expected_revision=self.revision, decision_step=step)
        if reply.get("decision_step") != step:
            raise RuntimeError("推理服务返回了过期的预测")
        return check_actions(reply["actions"], self.gripper_unit)

    def close(self):
        if self.ws is None:
            return
        ws, self.ws = self.ws, None
        try:
            ws.send(msgpack.packb({"op": "close", "session_id": self.sid}))
            ws.recv(timeout=0.5)
        finally:
            ws.close()
