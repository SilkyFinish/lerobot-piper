#!/usr/bin/env python3
"""
检查 checkpoint 中 action 的归一化统计（mean/std）。
若 std 过小，反归一化后的动作幅度会很小，导致 eval 时机械臂几乎不动。

用法:
    python scripts/check_action_stats.py outputs/train/conveyor_act/checkpoints/100000/pretrained_model
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Check action normalization stats in a pretrained policy")
    parser.add_argument("pretrained_path", type=str, help="Path to pretrained_model directory")
    args = parser.parse_args()
    root = Path(args.pretrained_path)

    # 1) Postprocessor unnormalizer state
    post_state_path = root / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"
    if not post_state_path.exists():
        print(f"[WARN] Not found: {post_state_path}")
        print("Cannot read action stats from postprocessor.")
        return

    try:
        from safetensors.torch import load_file
        state = load_file(str(post_state_path))
    except Exception as e:
        print(f"[ERROR] Failed to load {post_state_path}: {e}")
        return

    action_mean = state.get("action.mean")
    action_std = state.get("action.std")
    if action_mean is None or action_std is None:
        print("[WARN] Keys 'action.mean' or 'action.std' not found in state file.")
        print("Available keys:", list(state.keys()))
        return

    mean = action_mean.squeeze().tolist()
    std = action_std.squeeze().tolist()
    if hasattr(std, "__iter__") and not isinstance(std, (list, tuple)):
        std = [std]
    if hasattr(mean, "__iter__") and not isinstance(mean, (list, tuple)):
        mean = [mean]

    print("Action normalization stats (from postprocessor):")
    print("  mean:", [round(x, 5) for x in mean])
    print("  std: ", [round(x, 5) for x in std])
    print()

    min_std = min(std)
    max_std = max(std)
    if min_std < 1e-4:
        print("[!] 发现部分维度 std 非常小 (< 1e-4)。")
        print("    反归一化公式: action_real = action_norm * std + mean")
        print("    std 小 → 策略输出的归一化动作会被压缩到很小范围 → 机械臂几乎不动。")
        print("    建议: 检查训练数据中 action 的尺度；或考虑用 hotswap_stats 替换为更大的 std 再 eval。")
    elif max_std < 0.1:
        print("[!] 所有维度 std 都较小 (< 0.1)，eval 时动作幅度可能偏小。")
        print("    若训练数据本身动作变化就小，这是预期现象；否则请检查数据与归一化。")
    else:
        print("[OK] std 量级正常，若仍几乎不动，请排查: 观测 key 是否一致(rename_map)、state 维度与训练是否一致。")

    # 2) Config action shape
    config_path = root / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        out = config.get("output_features", {}).get("action", {})
        shape = out.get("shape", [])
        print()
        print("Config action shape:", shape)


if __name__ == "__main__":
    main()
