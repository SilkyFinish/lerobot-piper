"""Resolve an extracted package into new train/val dirs, without model dependencies."""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from piper_contract import read_json, validate, write_json


def resolve(root, output):
    root, output = root.resolve(), output.resolve()
    if output.exists() or output.is_relative_to(root):
        raise ValueError("Provide a fresh output directory outside the extracted package")
    info = validate(root, decode=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        prepared = Path(temp) / "resolved"
        for split in ("train", "val"):
            source = root / "prepared" / split
            if not source.exists():
                continue
            dest = prepared / split
            (dest / "meta").mkdir(parents=True)
            shutil.copyfile(source / "meta/tasks.jsonl", dest / "meta/tasks.jsonl")
            manifest = read_json(source / "manifest.template.json")
            if split == "train":
                shutil.copyfile(root / manifest["statistics"], dest / "dataset_stats.json")
            manifest["statistics"] = str(output / "train/dataset_stats.json")
            manifest["codec_path"] = str(root / manifest["codec_path"])
            for row in manifest["episodes"]:
                row["path"] = str(root / row["path"])
            write_json(dest / "manifest.json", manifest)
        prepared.rename(output)
    print(f"{info['episodes']} episodes checked. Training dataset: {output / 'train'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    resolve(Path(__file__).resolve().parents[1], parser.parse_args().output)
