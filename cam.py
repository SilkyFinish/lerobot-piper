import math
import os
import platform
import time
from pathlib import Path

import cv2
import numpy as np

MAX_INDEX = 60
PROBE_TIMEOUT = 0.8


def _backend() -> int:
    return cv2.CAP_V4L2 if platform.system() == "Linux" else cv2.CAP_ANY


def _candidates() -> list[str | int]:
    if platform.system() == "Linux":
        devs = sorted(Path("/dev").glob("video*"), key=lambda p: p.name)
        return [str(p) for p in devs] if devs else list(range(MAX_INDEX))
    return list(range(MAX_INDEX))


def _probe(target: str | int) -> bool:
    cap = cv2.VideoCapture(target, _backend())
    if not cap.isOpened():
        cap.release()
        return False
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    deadline = time.perf_counter() + PROBE_TIMEOUT
    ok = False
    while time.perf_counter() < deadline:
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            ok = True
            break
    cap.release()
    return ok


def find_cameras() -> list[str | int]:
    working = []
    for target in _candidates():
        if _probe(target):
            working.append(target)
            print(f"  可用: {target}")
    return working


def _has_cv_gui() -> bool:
    try:
        cv2.namedWindow("__probe__", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("__probe__")
        return True
    except cv2.error:
        return False


def _grid_size(n: int) -> tuple[int, int]:
    cols = max(1, math.ceil(math.sqrt(n)))
    return math.ceil(n / cols), cols


def preview_cv2(cameras: list[str | int], caps: list[cv2.VideoCapture]) -> None:
    for cam in cameras:
        cv2.namedWindow(str(cam), cv2.WINDOW_NORMAL)

    try:
        while True:
            for i, cap in enumerate(caps):
                ret, frame = cap.read()
                if ret and frame is not None:
                    cv2.imshow(str(cameras[i]), frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()


def preview_matplotlib(cameras: list[str | int], caps: list[cv2.VideoCapture]) -> None:
    import matplotlib.pyplot as plt

    rows, cols = _grid_size(len(caps))
    fig, axes = plt.subplots(rows, cols, squeeze=False)
    fig.canvas.manager.set_window_title("cameras (close window or Ctrl+C to quit)")

    try:
        while plt.fignum_exists(fig.number):
            for i, cap in enumerate(caps):
                r, c = divmod(i, cols)
                ax = axes[r][c]
                ret, frame = cap.read()
                if ret and frame is not None:
                    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                ax.set_title(str(cameras[i]), fontsize=9)
                ax.axis("off")
            fig.canvas.draw_idle()
            plt.pause(0.03)
    except KeyboardInterrupt:
        pass
    finally:
        plt.close(fig)


def preview_save(cameras: list[str | int], caps: list[cv2.VideoCapture]) -> None:
    out_dir = Path("cam_preview")
    out_dir.mkdir(exist_ok=True)
    print(f"无 GUI 可用，快照保存到 {out_dir.resolve()}，Ctrl+C 停止")

    try:
        while True:
            for i, cap in enumerate(caps):
                ret, frame = cap.read()
                if ret and frame is not None:
                    path = out_dir / f"{cameras[i]}.jpg".replace("/", "_")
                    cv2.imwrite(str(path), frame)
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n已停止")


def main() -> None:
    cameras = find_cameras()
    if not cameras:
        print("未找到可用摄像头")
        return

    print(f"共找到 {len(cameras)} 个摄像头")

    caps = [cv2.VideoCapture(c, _backend()) for c in cameras]
    for cap in caps:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    try:
        if _has_cv_gui():
            preview_cv2(cameras, caps)
        elif os.environ.get("DISPLAY"):
            preview_matplotlib(cameras, caps)
        else:
            preview_save(cameras, caps)
    finally:
        for cap in caps:
            cap.release()


if __name__ == "__main__":
    main()
