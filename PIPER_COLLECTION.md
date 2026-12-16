# PiPER 双臂采集与数据交接

适用于 5880 实验站的两套 PiPER 主从臂和一台俯视 RealSense。由 Windows 笔记本同时连接采集机和训练机，压缩包经笔记本转发，无需在本地保存。

[1. 启动](#1-检查设备并启动网页) · [2. 录制](#2-在浏览器采集) · [3. 回放验收](#3-转换校验和回放) · [4. 打包](#4-在采集机打包) · [5. 中转](#5-用笔记本中转到训练机) · [6. 训练机验收](#6-在训练机验收并生成索引)

**连续采集**　填写任务 → 一键启动遥操 → 等待已开启 → 按 → 录制。示范结束后，按 → 保存或按 ← 放弃，自动回位并恢复跟随。全部结束点“停止遥操”。

**每批数据**　记录目录与条数 → 转换与校验 → 回放抽查 → 打包 → 笔记本中转 → 训练机验收并生成索引。

| 操作位置 | 负责的步骤 | 主要路径 |
| --- | --- | --- |
| Windows PowerShell | 启动采集、打开回放、转发压缩包 | 回放目录 `D:\robot_data\piper\` |
| 采集服务器 `fuxin_exp` | 录制、转换、打包 | 仓库 `~/zwr/lerobot-piper`，数据盘 `/media/fuxin/data` |
| 训练机 Bash | 校验、解压、生成训练索引 | 默认接收目录 `~/piper_inbox/`，可改为训练节点共享目录 |

> 建议先单独试采 3–5 条，完成第 3 节的回放验收后再开始正式批次。命令按顺序执行，遇到报错先核查。每批数据只使用一个任务描述。

## 1. 检查设备并启动网页

### 1.1 核对采集机

**Windows PowerShell · 窗口 A**　确认能通过 SSH 访问实验室服务器。

```powershell
ssh fuxin_exp 'cd ~/zwr/lerobot-piper && git log -1 --oneline && git status --short && mountpoint /media/fuxin/data && df -h /media/fuxin/data && ip -brief link show type can'
```

- [ ] 确认服务器使用预期的代码版本。本地提交不会自动同步到服务器。如需更新，先结束采集、确认改动已推送，再在干净的服务器仓库中执行 `git pull --ff-only`。
- [ ] 数据盘已挂载，有空间同时保存原始录像、导出目录和压缩包。程序在可用空间少于 2 GiB 时拒绝开始录制。
- [ ] 四个 CAN 接口均已启用。左侧为 `leftleader`、`leftfollower`，右侧为 `rightleader`、`rightfollower`。
- [ ] 已连接俯视相机 `215322071939`，无需腕部相机。没有 Evo-RL 或其他程序同时控制机械臂。

### 1.2 启动服务

**Windows PowerShell · 窗口 A**　启动脚本会激活 `mem_collect` 环境。

```powershell
ssh -t -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 fuxin_exp 'cd ~/zwr/lerobot-piper && bash scripts/mem_collect.sh'
```

保持窗口 A 打开。浏览器访问 <http://127.0.0.1:8765/>，只用一个控制页。若页面已能打开，直接使用已有服务。

<details>
<summary>服务器上的服务仍在运行，只有 SSH 隧道断开</summary>

在 Windows PowerShell 中只恢复端口转发，避免重复启动服务。

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8765:127.0.0.1:8765 fuxin_exp
```

</details>

## 2. 在浏览器采集

选择 **返回初始位** 会使用原有预设。选择 **回全零位** 会让四台臂的 J1–J6 以 0° 为目标，四只夹爪仍使用预设开度 69.370 mm。两种操作都不会改写编码器零点，也不会自动开启跟随。

> **一键启动和录制中的保存、放弃都会自动驱动四台臂和夹爪回位。** 按实验室规程先验证运动路径，确保运动区无人、无障碍，夹爪空载，实体急停可用。本站没有自动碰撞检测。网页停止按钮和 Esc 只停止发送新目标，电机仍可能使能。出现异常按现场规程处理。

每次回位时，程序会[自动检查并恢复角色](docs/mem_collect.md)。若从臂示教已结束但模式未退出，程序会请求 CAN 关节控制。若主臂处于待机、未使能且持续发送从臂反馈，程序会请求恢复示教输入。录制或回放示教时不能接管。恢复失败时请查看网页提示并现场检查。

### 2.1 每批开始时做一次

1. 点 **连接并自检**。确认俯视图覆盖两只从臂的工作区，左右关节和夹爪反馈都有值。展开“接口与诊断详情”查看四个适配器和各项检查结果。黄色代表待确认，例如静止主臂可能不发帧。红色代表检查失败，请处理后点 **重新自检**。连接和自检不会切换角色或使能机械臂。
2. 填写 **任务描述**，例如 `Pass the red block from the left gripper to the right gripper.`。这是模型使用的语言指令，同一数据集的所有示范共用这句话。

### 2.2 连续采集

**点启动、保存或放弃之前**，松开主臂，确认夹爪空载且四台臂的整段回位路径无人、无障碍。三个操作都将触发自动回位，连续模式不再弹出确认框。

| 操作 | 结果 |
|---|---|
| 点一次 **一键启动遥操** | 自动自检、返回[初始位](scripts/mem_collect_home.json)、对齐和跟随。等待“已开启”后再操作 |
| 按 **→** | 开始录制，确认计时和有效帧数在增加 |
| 录制时按 **→** | 停止并保存，验收后重新自检、回位、恢复跟随。检查计数增加 1 |
| 录制时按 **←** | 立即放弃当前段，计数不变，重新自检、回位、恢复跟随 |
| 等待“已开启”后按 **→** | 开始下一条。自动回位过程不会录入 |
| 点击 **停止遥操** 或按 **Esc** | 结束连续模式，不再自动回位 |

只在采集网页位于前台并持有控制权时响应方向键。切换窗口会停止跟随。写盘、验收、回位及输入文字时不接受方向键录制。达到 120 秒、失焦或发生异常时，检查是否存在待保存片段。验收失败时保留已经写入的数据，停止检查原因，不要重复保存。

新版网页的 `state` 和 `action` 仍为 14 维，左右夹爪（下标 6、13）保存实际从臂开度，单位 mm。与旧二值数据分开采集。首条保存后核对两侧开度最小值和最大值，并检查抓放画面。

- **高级操作 · 分步控制** 保留原入口。可以手动执行“返回初始位”或“回全零位” → “开启跟随” → “开始录制” → “停止录制” → “保存本段”。“仅恢复角色”只执行符合条件的模式切换，可能改变保持力。确认四台臂静止空载、有支撑且工作区已清空后使用。
- **同一任务继续采集** 时沿用当前数据集。切换任务或从试采切到正式批次时，先保存并记下原目录，再点 **新建数据集**。

**采集中查看已保存的示范**　保存并等验收完成，点“停止遥操”，保持设备连接。在“数据集回放与打包”里选择第几条（从 1 开始，默认最新一条），点“生成单条回放” → “打开第 N 条回放”。原页面保持打开，查看完回到该页面即可继续追加。已生成的条目可直接再次打开。无需填写任务短名或新建数据集。

生成期间实时画面继续更新，录制和遥操按钮暂时不可用。单条回放只读取已保存的数据，HTML 单独保存在 `/media/fuxin/data/zwr/previews/<批次目录名>/`。打包前仍需完成整批转换和校验。

### 2.3 结束本批

**网页处理当前批次**　保存并断开设备后，先保留当前数据集，不要点“新建数据集”或退出服务。展开“数据集回放与打包”，填写任务短名，选择第几条（从 1 开始）。点“生成回放”完成整批转换、校验和所选示范的回放生成。点“打开回放”核对视频和曲线后，点“打包数据集”。记录页面给出的压缩包路径，批次名是去掉 `.tar.zst` 的文件名。网页打包后，在笔记本 PowerShell 设置 `$SourceDir` 和 `$Batch`（见第 3.3 节），直接进入第 5 节。

**命令行处理**　历史批次或希望手动验收时，使用下面第 3、4 节。命令行回放序号从 0 开始。

记录网页上的 **当前数据集完整路径、已保存条数、任务描述**。确认没有待保存段后，点 **断开设备**，按现场规程结束设备操作。若本次由窗口 A 启动服务，此时可以按 Ctrl+C 退出。重启服务会新建目录，未保存段无法跨进程恢复。

## 3. 转换、校验和回放

### 3.1 设置本批参数

**Windows PowerShell · 窗口 A**　登录采集机。后续标记为“采集机 Bash”的命令在这个会话执行。

```powershell
ssh fuxin_exp
```

**采集机 Bash · 窗口 A**　将 `RAW` 改为刚才记录的完整路径，`TASK` 改为简短的任务标识。短名只用英文字母、数字、下划线或短横线。重新导出同一批时递增 `VERSION`，不要覆盖旧目录。

```bash
cd ~/zwr/lerobot-piper
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate mem_collect
export PYTHONPATH="$PWD/src" LEROBOT_SKIP_TRANSFORMERS=1 HF_HUB_OFFLINE=1

RAW='/media/fuxin/data/zwr/mem_collect/piper_YYYYMMDD_HHMMSS_XXXXXXXX'
RAW="${RAW%/}"
TASK='red_block_handover'
VERSION=1
BATCH="${TASK}_${RAW##*/}_v${VERSION}"
EXPORTS='/media/fuxin/data/zwr/exports'
OUT="$EXPORTS/$BATCH"
echo "批次名  $BATCH"
echo "导出目录  $OUT"
```

记下输出的 **批次名**，回放和传输时都用它。重新登录采集机后先重跑本节的变量设置，已完成的转换无需重复执行。

### 3.2 转换并核对

**采集机 Bash · 窗口 A**　转换需要 NumPy、OpenCV、PyAV、PyArrow 和 h5py。打包需要 GNU tar 和 zstd。

```bash
(
  set -eo pipefail
  mountpoint -q /media/fuxin/data
  test -f "$RAW/meta/info.json"
  test ! -e "$OUT"
  python -m lerobot.datasets.piper_rmbench convert --input "$RAW" --task-name "$TASK" --output "$OUT"
  python -m lerobot.datasets.piper_rmbench validate --dataset "$OUT"
  cat "$OUT/conversion_report.json"
)
```

核对 `episodes` 等于网页已保存条数，`instruction` 等于任务描述，`source_robot` 为 `bi_piper`。检查 `warnings`，若有关节或夹爪变化过小的提示，结合回放判断原因。

### 3.3 生成并打开回放

**采集机 Bash · 窗口 A**　首条序号为 `0`。建议抽查首条、中间和末条。换序号时同步修改下面两个代码块中的 `EP`。

```bash
EP=0
python -m lerobot.datasets.piper_rmbench preview --dataset "$OUT" --episode "$EP" --output "${OUT}_ep${EP}.html"
```

**Windows PowerShell · 新开窗口 B**　复制第 3.1 节输出的批次名，替换下方占位文字。重新打开 PowerShell 时只需重跑这个设置块。

```powershell
$Batch = '替换为批次名'
if ($Batch -notmatch '^[A-Za-z0-9_][A-Za-z0-9_-]*$') { throw '请核对批次名' }
$LocalDir = Join-Path 'D:\robot_data\piper' $Batch
$SourceDir = '/media/fuxin/data/zwr/exports'
New-Item -ItemType Directory -Force -Path $LocalDir | Out-Null
Set-Location -LiteralPath $LocalDir -ErrorAction Stop
```

**Windows PowerShell · 窗口 B**　下载回放并在本机浏览器打开。

```powershell
$EP = 0
$Preview = "${Batch}_ep${EP}.html"
scp "fuxin_exp:$SourceDir/$Preview" .
if ($LASTEXITCODE -eq 0) { Start-Process -FilePath (Join-Path $LocalDir $Preview) } else { throw '回放下载失败' }
```

- [ ] 视频清晰，示范从起点到任务完成均有记录，没有明显卡帧或意外中断。
- [ ] 左右臂曲线与动作对应，夹爪开合时机正确，图像和动作没有明显错位。
- [ ] 本批已通过校验和人工回放，再进行打包。回放 HTML 单独保存，不放入导出目录。

## 4. 在采集机打包

**采集机 Bash · 窗口 A**　沿用第 3.1 节的 `$OUT`，回放通过后执行。

```bash
python -m lerobot.datasets.piper_rmbench package --dataset "$OUT" --output "$OUT.tar.zst"
```

只需传输生成的 `.tar.zst`。原始数据留在采集机，包内已包含文件校验清单。

## 5. 用笔记本中转到训练机

**笔记本 PowerShell · 窗口 B**　沿用第 3.3 节的 `$SourceDir` 和 `$Batch`。将 `train_host` 换成训练机的 SSH 别名或 `用户名@主机`。

首次使用时，在笔记本执行 `ssh train_host 'mkdir -p ~/piper_inbox'` 创建接收目录。之后每批只需一条传输命令。

```powershell
scp -3 "fuxin_exp:$SourceDir/${Batch}.tar.zst" "train_host:piper_inbox/"
```

[`scp -3`](https://man.openbsd.org/scp.1#3) 让数据从采集机经笔记本转发到训练机。传输期间笔记本须保持与两端的 SSH 连接，采集机无需登录训练机。

## 6. 在训练机验收并生成索引

**笔记本 PowerShell**　传输完成后，运行 `ssh train_host` 登录训练机。

**训练机 Bash**　填入第 3.1 节输出的批次名，不带 `.tar.zst` 后缀。

```bash
cd ~/piper_inbox
BATCH='替换为批次名'
```

### 6.1 解压、检查包内文件并绑定路径

在同一终端执行。训练机需要 NumPy、h5py、GNU tar 和 zstd。使用新的解压目录和索引目录，仅处理来自可信采集机的压缩包。

```bash
(
  set -eo pipefail
  : "${BATCH:?请先设置批次名}"
  test ! -e "$BATCH"
  test ! -e "${BATCH}_bound"
  python -c 'import numpy, h5py'
  tar --zstd -xf "$BATCH.tar.zst"
  (cd "$BATCH" && sha256sum --quiet -c checksums.sha256)
  python "$BATCH/tools/resolve_paths.py" --output "$PWD/${BATCH}_bound"
  python - "$BATCH" <<'PY'
import json
import sys
from pathlib import Path

batch = Path(sys.argv[1])
bound = Path(f"{batch}_bound")
report = json.loads((batch / "conversion_report.json").read_text(encoding="utf-8"))
counts = {}
for split in ("train", "val"):
    manifest = bound / split / "manifest.json"
    if manifest.is_file():
        counts[split] = len(json.loads(manifest.read_text(encoding="utf-8"))["episodes"])
if not counts.get("train") or sum(counts.values()) != report["episodes"]:
    raise SystemExit("索引条数与导出报告不一致")
print("分组条数", counts, "总条数", report["episodes"])
print("训练入口", (bound / "train/manifest.json").resolve())
PY
)
```

### 6.2 交接完成标准

- [ ] 训练机解压成功，包内 `checksums.sha256` 校验无报错。
- [ ] 训练集与验证集条数之和等于网页保存条数。只有一条示范时可以没有验证集。
- [ ] 已记录输出的 `<批次名>_bound/train/manifest.json` 路径，训练节点能访问解压目录和索引目录。

**保留解压目录。** 索引引用其中的 HDF5 文件和解码器。移动数据后需要使用新目录再次运行 `resolve_paths.py`。至此完成数据交接，模型特征提取和训练另行进行。

## 附录 · 训练端数据约定

| 项目 | 约定 |
| --- | --- |
| 原始数据 | LeRobot v3，单路 `primary`，RGB 640 × 480，目标 30 FPS |
| 导出数据 | RMBench 兼容 HDF5，单路 `cam_head`，RGB 320 × 240 |
| 状态和动作 | 各 14 维，依次为左臂 6 关节、左夹爪、右臂 6 关节、右夹爪 |
| 单位 | 绝对关节角用弧度，夹爪闭合为 0、张开为 1 |
| 时间对齐 | `action[t]` 已是下一次采样的从臂反馈，训练时不要再平移。设备间没有硬件同步保证 |
| 语言指令 | 来自网页的任务描述，`TASK` 是导出时的任务短名 |

进一步查阅 [网页采集与异常处理](docs/mem_collect.md) · [遥操运动规则](docs/mem_collect_checks.md) · [Piper 导出格式与训练端检查](docs/piper_to_v4_moe.md)。
