"""Read an exported manifest with the target model repo's installed dependencies. No encoders."""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np


def check(jepa_root, prepared):
    sys.path[:0] = [str(jepa_root / "src"), str(jepa_root)]
    import torch
    from vjepa_policy.datasets.lerobot_video import read_instructions
    from vjepa_policy.datasets.normalization import ActionStateNormalizer
    from vjepa_policy.datasets.rmbench import image_decoder, read_joint_vector
    from vjepa_policy.datasets.transforms import VideoClipTransform
    from vjepa_policy.memory_config import full_history_config

    config = full_history_config("v4_moe", "bert")
    if (config.cameras, config.action_dim, config.raw_state_dim, config.action_horizon) != (
        ("cam_head",),
        14,
        14,
        32,
    ):
        raise ValueError("Incompatible training repository contract")
    transform = VideoClipTransform((config.image_size,) * 2)
    for split in ("train", "val"):
        folder = prepared / split
        if split == "val" and not folder.exists():
            continue
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["action_contract"] != config.action_contract:
            raise ValueError("Action contract mismatch")
        normalizer = ActionStateNormalizer.load(manifest["statistics"])
        prompts = read_instructions(folder)
        decode = image_decoder(manifest["codec_path"])
        for row in manifest["episodes"]:
            with h5py.File(row["path"], "r") as f:
                s, a = (read_joint_vector(f, group) for group in ("state", "action"))
                if (
                    s.shape != a.shape
                    or s.shape != (row["frames"], 14)
                    or not np.allclose(a[:-1], s[1:], atol=1e-6, rtol=0)
                    or row["instruction"] not in prompts.values()
                ):
                    raise ValueError(f"Bad episode {row['source_episode']}")
                normalized = normalizer(
                    {"observation.state": torch.from_numpy(s), "action": torch.from_numpy(a)}
                )
                if not all(torch.isfinite(v).all() for v in normalized.values()):
                    raise ValueError("Nonfinite normalized features")
                restored = normalizer.unnormalize_action(normalized["action"])
                if not np.allclose(restored.numpy(), a, atol=1e-4, rtol=0):
                    raise ValueError("Action round-trip failed; check degenerate quantiles")
                rgb = f["vision/cam_head/colors"]
                clip = np.stack([decode(rgb[i]) for i in (0, len(s) // 2, len(s) - 1)])
                frames = transform(torch.from_numpy(clip).permute(0, 3, 1, 2))
                if frames.shape != (3, 3, 224, 224) or not torch.isfinite(frames).all():
                    raise ValueError("Unexpected V-JEPA RGB transform")
        print(split, len(manifest["episodes"]), "episodes OK", config.model_version)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jepa-root", type=Path, required=True)
    p.add_argument("--prepared", type=Path, required=True)
    args = p.parse_args()
    check(args.jepa_root.resolve(), args.prepared.resolve())
