"""Convert, inspect, validate or archive Piper recordings."""

import argparse
from pathlib import Path

from .portable.piper_contract import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("convert")
    export.add_argument("--input", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--task-name", required=True)
    export.add_argument("--camera", default="primary")
    export.add_argument("--train-ratio", type=float, default=0.9)
    export.add_argument("--seed", type=int, default=7)
    check = commands.add_parser("validate")
    preview = commands.add_parser("preview")
    pack = commands.add_parser("package")
    for cmd in (check, preview, pack):
        cmd.add_argument("--dataset", type=Path, required=True)
    preview.add_argument("--episode", type=int, default=0)
    preview.add_argument("--output", type=Path, required=True, help="HTML file to open in a browser")
    pack.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "convert":
        from .export import convert

        print(convert(args.input, args.output, args.task_name, args.camera, args.train_ratio, args.seed))
    elif args.command == "validate":
        print(validate(args.dataset))
    elif args.command == "package":
        from .export import package

        package(args.dataset, args.output)
    else:
        from .preview import render

        render(args.dataset, args.episode, args.output)


if __name__ == "__main__":
    main()
