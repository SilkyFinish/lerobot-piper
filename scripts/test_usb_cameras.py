#!/usr/bin/env python3
"""
快速预览当前系统所有可用 USB 摄像头画面。

用法:
    python scripts/test_usb_cameras.py
    python scripts/test_usb_cameras.py --separate
    python scripts/test_usb_cameras.py --devices /dev/video0 /dev/video4

按键: q / ESC 退出
"""
from __future__ import annotations

import argparse
import math
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

MAX_OPENCV_INDEX = 60
PROBE_TIMEOUT_MS = 800


def _backend() -> int:
    return cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY


def _candidates() -> list[str | int]:
    if platform.system() == "Linux":
        return [str(p) for p in sorted(Path("/dev").glob("video*"), key=lambda p: p.name)]
    return list(range(MAX_OPENCV_INDEX))


def _has_capture_format(path: str) -> bool:
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "-d", path, "--list-formats-ext"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=2,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return True

    in_capture = False
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("Type:"):
            in_capture = "Video Capture" in s and "Metadata" not in s
        elif in_capture and s.startswith("["):
            return True
    return False


def _probe(target: str | int) -> bool:
    cap = cv2.VideoCapture(target, _backend())
    if not cap.isOpened():
        cap.release()
        return False
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    deadline = time.perf_counter() + PROBE_TIMEOUT_MS / 1000.0
    ok = False
    while time.perf_counter() < deadline:
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            ok = True
            break
    cap.release()
    return ok


def find_devices(candidates: list[str | int] | None = None) -> list[str | int]:
    if candidates is None:
        candidates = _candidates()
    working: list[str | int] = []
    for target in candidates:
        if platform.system() == "Linux" and not _has_capture_format(str(target)):
            continue
        if _probe(target):
            working.append(target)
    return working


def _grid_size(n: int) -> tuple[int, int]:
    cols = max(1, math.ceil(math.sqrt(n)))
    return math.ceil(n / cols), cols


def preview_grid(devices: list[str | int], tile_w: int, tile_h: int) -> None:
    caps = [cv2.VideoCapture(d, _backend()) for d in devices]
    for cap in caps:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    rows, cols = _grid_size(len(caps))
    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    cv2.namedWindow("cameras", cv2.WINDOW_NORMAL)

    try:
        while True:
            for i, cap in enumerate(caps):
                ret, frame = cap.read()
                if not ret or frame is None:
                    continue
                r, c = divmod(i, cols)
                tile = cv2.resize(frame, (tile_w, tile_h))
                y, x = r * tile_h, c * tile_w
                canvas[y : y + tile_h, x : x + tile_w] = tile
            cv2.imshow("cameras", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()


def preview_separate(devices: list[str | int]) -> None:
    caps = [cv2.VideoCapture(d, _backend()) for d in devices]
    for cap in caps:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for i in range(len(caps)):
        cv2.namedWindow(str(i), cv2.WINDOW_NORMAL)

    try:
        while True:
            for i, cap in enumerate(caps):
                ret, frame = cap.read()
                if ret and frame is not None:
                    cv2.imshow(str(i), frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview USB camera feeds.")
    parser.add_argument("--devices", nargs="+", help="e.g. /dev/video0 /dev/video4")
    parser.add_argument("--tile-width", type=int, default=480)
    parser.add_argument("--tile-height", type=int, default=360)
    parser.add_argument("--separate", action="store_true")
    args = parser.parse_args()

    candidates: list[str | int] | None = None
    if args.devices:
        candidates = [int(d) if re.fullmatch(r"\d+", d) else d for d in args.devices]

    devices = find_devices(candidates)
    if not devices:
        print("No cameras found.", file=sys.stderr)
        sys.exit(1)

    if args.separate:
        preview_separate(devices)
    else:
        preview_grid(devices, args.tile_width, args.tile_height)


if __name__ == "__main__":
    main()
