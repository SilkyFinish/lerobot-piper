"""Read-only station diagnostics for the collection page, independent of the control lease."""

import fcntl
import os
import shutil
import time
from pathlib import Path

from . import software_follow as sf

WINDOW = 0.50
PORTS = {
    "leftleader": "左主臂",
    "rightleader": "右主臂",
    "leftfollower": "左从臂",
    "rightfollower": "右从臂",
}


def adapter(port):
    path = Path("/sys/class/net") / port
    serial = (path / "device/../serial").read_text().strip()
    if serial != sf.SERIALS[port]:
        raise ValueError(f"USB-CAN 不匹配，收到 {serial}")
    if (path / "operstate").read_text().strip() != "up":
        raise ValueError("CAN 接口未启动")
    return serial


def check_lock():
    # Probe an existing advisory lock, never create the lock file or acquire a control lease.
    try:
        fd = os.open(sf.LOCK, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise ValueError("控制锁被占用，请检查其他程序") from exc
    finally:
        os.close(fd)


def arm_status(port, frames, now, limits):
    leader = port.endswith("leader")
    targets = [mid for mid in sf.TARGET if mid in frames]
    if leader and sf.STATUS not in frames:
        if any(mid in frames for mid in (*sf.POSE, *sf.DRIVES)):
            raise ValueError("主臂有反馈但缺少状态帧")
        if not targets:
            return "wait", "无目标帧，静止或未连接", "需在回位时验证通信和驱动"
        fresh = sf.fresh_values(frames, sf.TARGET, now, WINDOW)
        if any(v is None for v in fresh):
            return "wait", "示教输入不完整", "静止轴可能不发帧，需在回位时核实"
        for i, (lo, hi) in enumerate(limits[:6]):
            lower, upper = sf.leader_joint_bounds(i, lo, hi)
            if not lower <= fresh[i] <= upper:
                raise ValueError(f"J{i + 1} 示教目标超出范围")
        if fresh[6] > sf.MAX_LEADER_GRIPPER_TARGET_RAW:
            raise ValueError("夹爪示教目标超出范围")
        return "ok", "收到示教输入", "关节与夹爪目标完整，驱动待回位时核实"

    if targets:
        raise ValueError("反馈总线同时收到运动目标，请排查其他控制器")
    if sf.STATUS not in frames:
        raise ValueError("缺少状态反馈，请检查供电和连接")
    status = frames[sf.STATUS][1]
    if status[3] not in (0, 2) or (status[0] == 2 and not sf.stopped_teaching(status)):
        raise ValueError("示教或回放未结束，请现场核实")
    pose, mode, drives = sf.feedback(port, frames, now, allow_stopped_teach=not leader)
    issue = sf.pose_limit_issue(pose, limits, leader=leader)
    if issue:
        raise ValueError(issue)
    if any(drives) and not all(drives):
        raise ValueError("六个关节使能状态不一致")
    detail = f"六轴反馈正常 · {sum(bool(d) for d in drives)}/6 使能 · 夹爪 {pose[6] / 1000:.1f} mm"
    if leader:
        if status[0] or status[3] or any(drives):
            raise ValueError("主臂处于输出角色且未待机，请现场检查")
        return "wait", "反馈角色，待恢复示教输入", detail
    if sf.stopped_teaching(status):
        return "wait", "示教已结束，待切回 CAN", detail
    if any(drives) and not mode:
        raise ValueError("已使能但未进入 CAN 关节模式")
    return "ok", "CAN 关节模式" if mode else "输出待命", detail


class StationCheck:
    """Sample separate listen-only sockets over several camera ticks. No waits in the recorder."""

    def __init__(self, root, mount, home, serial):
        self.readers = {}
        self.items = {}
        self.serial = serial
        self.limits = {}
        self.started = time.monotonic()
        self.camera_stamps = []
        for port, name in PORTS.items():
            try:
                usb = adapter(port)
                self.readers[port] = sf.Monitor(port, (*sf.TARGET, *sf.POSE, sf.STATUS, *sf.DRIVES))
                self.row(port, name, "pending", "正在监听", usb)
            except Exception as exc:
                self.row(port, name, "error", str(exc))
        try:
            check_lock()
            self.row("lock", "控制权", "ok", "控制锁空闲", "接管时仍会检查独占锁和运动目标")
        except Exception as exc:
            self.row("lock", "控制权", "error", str(exc))
        try:
            if mount is not None and not mount.is_mount():
                raise ValueError("数据盘未挂载")
            if (
                not root.is_dir()
                or not os.access(root, os.W_OK | os.X_OK)
                or os.statvfs(root).f_flag & os.ST_RDONLY
            ):
                raise ValueError("保存目录不可写")
            free = shutil.disk_usage(root).free / 1024**3
            self.row("disk", "数据盘", "ok" if free >= 2 else "error", f"可用 {free:.1f} GiB", str(root))
        except Exception as exc:
            self.row("disk", "数据盘", "error", str(exc))
        try:
            for side in sf.SIDES:
                limits = sf.station_limits(side)
                self.limits[side] = limits
                if len(home) != 7 or any(
                    type(x) is not int or not lo <= x <= hi for x, (lo, hi) in zip(home, limits, strict=True)
                ):
                    raise ValueError(f"{side} 预设超出站点限位")
            self.row("home", "初始位置", "ok", "双侧预设有效", "实际姿态与零点仍需现场核对")
        except Exception as exc:
            self.row("home", "初始位置", "error", str(exc))
        self.row("camera", "俯视相机", "pending", "等待新画面")

    def row(self, key, label, level, text, detail=""):
        self.items[key] = {"key": key, "label": label, "level": level, "text": text, "detail": detail}

    def sample(self, robot):
        cam = robot.cameras.get("primary")
        stamp = getattr(cam, "latest_timestamp", None)
        if stamp is not None and (not self.camera_stamps or stamp > self.camera_stamps[-1]):
            self.camera_stamps.append(stamp)
        for port, reader in tuple(self.readers.items()):
            try:
                reader.read()
            except Exception as exc:
                self.row(port, PORTS[port], "error", str(exc))
                self.readers.pop(port).close()
        if time.monotonic() - self.started < WINDOW:
            return None
        try:
            now = time.time()
            for port, reader in self.readers.items():
                try:
                    side = "left" if port.startswith("left") else "right"
                    level, text, detail = arm_status(port, reader.frames, now, self.limits[side])
                    self.row(port, PORTS[port], level, text, f"USB {sf.SERIALS[port]} · {detail}")
                except Exception as exc:
                    self.row(port, PORTS[port], "error", str(exc), f"USB {sf.SERIALS[port]}")
            try:
                if not cam or not cam.is_connected or cam.serial_number != self.serial:
                    raise ValueError("相机断开或序列号不匹配")
                stamp = cam.latest_timestamp
                if stamp is None or not 0 <= time.perf_counter() - stamp <= 0.5:
                    raise ValueError("未收到新画面")
                if len(self.camera_stamps) < 2:
                    raise ValueError("未观察到连续新帧")
                hz = (len(self.camera_stamps) - 1) / (self.camera_stamps[-1] - self.camera_stamps[0])
                self.row(
                    "camera",
                    "俯视相机",
                    "ok",
                    f"640 × 480 · {hz:.1f} Hz",
                    f"序列号 {self.serial} · 自检读取频率",
                )
            except Exception as exc:
                self.row("camera", "俯视相机", "error", str(exc))
            return self.result()
        finally:
            self.close()

    def result(self):
        levels = {row["level"] for row in self.items.values()}
        level = next((v for v in ("pending", "error", "wait") if v in levels), "ok")
        return {"level": level, "at": time.strftime("%H:%M:%S"), "items": list(self.items.values())}

    def close(self):
        for reader in self.readers.values():
            reader.close()
        self.readers.clear()


def connection_failure(reason):
    items = []
    for port, name in PORTS.items():
        try:
            serial = adapter(port)
            level, text = "wait", "接口在线，未验证通信"
        except Exception as exc:
            level, text, serial = "error", str(exc), ""
        items.append({"key": port, "label": name, "level": level, "text": text, "detail": serial})
    items.append({"key": "connect", "label": "设备连接", "level": "error", "text": reason, "detail": ""})
    return {"level": "error", "at": time.strftime("%H:%M:%S"), "items": items}
