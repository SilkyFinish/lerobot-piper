# Piper 单主相机数据交接

采集端把 LeRobot v3.0 录像导出为单相机、单任务的 RMBench 兼容包。训练端负责 BERT、视觉编码、特征缓存、打包特征和优化器。这里没有训练依赖或模型权重。适配依据为参考版本 jepa_mem-a1008 的 c703948，使用不同版本时检查接收方接口。

## 1. 录制

在采集机仓库根目录使用单独的 Python 3.12 环境。以下示例使用 Bash，打包需要 GNU tar 和 zstd。可用以下命令安装并查看相机。

```bash
python -m pip install -e '.[piper-export]' piper_sdk==0.6.2 'python-can>=4.2,<5'
python scripts/test_usb_cameras.py
```

优先使用独立采集环境。采集不需要安装 Transformers。已经装有该库时，参考环境中的 Transformers 5.10.4 会在导入 GR00T 时触发 backbone_cfg 错误，测试隔离环境使用 5.3.0 通过了 RecordConfig 参数解析。不要因此改动训练环境。

### 单臂遥操作（默认）

确认主相机编号、对应的 CAN 口和 Piper 自带主从遥操作已就绪。下面例子录制三条，每条最多 60 秒。默认 can0，可用 PIPER_CAN 配置。末尾的 12 是相机编号，按采集机实测替换。脚本只读从臂反馈，关闭上传，拒绝覆盖或续写已有目录。

```bash
bash scripts/record_piper.sh "$PWD/recordings/tape" tape 'place the tape in the plate' 3 12
```

### 双臂遥操作（--dual）

使用两套已经配对的 Piper 主从臂。采集机分别读取左、右从臂所在的两个 SocketCAN 接口。两只主臂由操作者控制，脚本不使能机械臂、不发送运动指令。先核对实际左右映射，默认左 can0、右 can1。主相机应能同时拍到两只从臂。

```bash
PIPER_LEFT_CAN=can0 PIPER_RIGHT_CAN=can1 \
  bash scripts/record_piper.sh --dual "$PWD/recordings/handover" handover 'pass the tape from left to right' 3 12
```

直接使用 lerobot-record 时，选择 `--robot.type=bi_piper --robot.left_can_name=can0 --robot.right_can_name=can1`，省略 --teleop 和 --policy。每轮依次取左右臂最新反馈和一张主相机图像。启动时等待两侧的关节和夹爪反馈，采集中任一反馈超过默认 1 秒未更新会报错停止。可用 `--robot.feedback_timeout_s` 调整。该检查不能保证两臂与图像硬件同步。

每帧状态和动作都按 left_joint_1.pos 到 left_joint_6.pos、left_gripper.pos、right_joint_1.pos 到 right_joint_6.pos、right_gripper.pos 排列。先试录一条，分别移动左右臂并开合夹爪，导出后对照视频检查两组曲线。导出命令与单臂相同，把下例中的 tape 换成 handover 即可。转换器根据 robot_type 自动选择布局。

两个模式都只打开 primary，默认 RGB 640×480，30 FPS。按右方向键提前结束一段，左方向键重录，Esc 停止。先确认键盘监听及画面正常，等文件写入结束再导出。数据集时间来自帧序号和标称 FPS，不能据此判断相机和关节是否硬件同步。

## 2. 导出、检查与打包

只有本地数据时，无需机械臂 SDK 或完整训练环境。在包含 numpy、opencv-python-headless、av、pyarrow、h5py 的 Python 3.12 环境中从本仓库运行以下命令。

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export DATA="$PWD/exports/tape_v1"
python -m lerobot.datasets.piper_rmbench convert --input "$PWD/recordings/tape" --task-name tape --output "$DATA"
python -m lerobot.datasets.piper_rmbench validate --dataset "$DATA"
python -m lerobot.datasets.piper_rmbench preview --dataset "$DATA" --episode 0 --output "$PWD/exports/episode0.html"
python -m lerobot.datasets.piper_rmbench package --dataset "$DATA" --output "$DATA.tar.zst"
```

预览在本地浏览器打开，含视频画面和关节曲线，按敏感数据保存。目录和归档都需使用新路径。将一个 tar.zst 传到训练端，保存打包时打印的 SHA-256 以便核对。原始录像、预览、导出包和解析结果都不要提交到公共代码仓库。推荐先验证 3 到 5 条短轨迹。

- 输入为外部主从示范，按 meta/info.json 里的字段名重排关节，依照每段的 Parquet 和视频索引独立定位。旧双相机录像默认只取 primary，可用 --camera 指定另一条流。视频匹配容差为 0.45 帧，拒绝缺帧、时序异常、夹爪编码不符合数据版本和非有限数。
- 每只手臂的观测是六个绝对关节角（弧度）和夹爪（网页新批次为连续毫米，旧版为闭 0、开 1），不支持末端 XYZ + 姿态。action[t] 已经等于下一采样时刻的从臂反馈，禁止再平移。验证 action[:-1] 与 state[1:] 的最大绝对误差不超过 1e-6，最后一个动作原样保存。模型控制的评估录像不满足这个约定。
- 新版网页数据在原始 `meta/info.json` 中标记 `piper_gripper_unit=mm`。导出为 `piper_head_v2`，HDF5 的 `gripper_unit` 属性、manifest 以及统计文件元数据均标明 mm。夹爪保留毫米值。旧数据缺少单位时按原 `piper_head_v1` 二值约定读取。训练前检查接收端支持连续值，不要混用两种统计。推理服务需同样声明毫米单位。
- HDF5 中 vision/cam_head/colors 为按帧 LZF 压缩的 RGB uint8 [T,240,320,3]，从原图等通道缩放，不翻转。state 和 action 都用 RMBench 的 left_arm_joint_states、left_ee_joint_states、right_arm_joint_states、right_ee_joint_states。双臂数据按左 7 维、右 7 维直接保存，预览和统计覆盖全部 14 维。单臂数据后七维补零，模型原有损失仍计入占位维度。模型输出先反归一化，只有单臂数据才截取前七维。
- 默认 --train-ratio 0.9 --seed 7，按整条轨迹划分，多条轨迹且比例小于 1 时至少留一条验证，单条或比例为 1 时全用作训练。仅训练集计算 QUANTILE 统计，检查 conversion_report.json 中的有效关节和夹爪分位数退化警告。建议检查夹爪是否完整开合、图像是否重复或延迟。不要混入其它任务。
- 这是自定义 Piper 格式，缺少官方三视角和仿真元信息。不要使用要求 50 条官方示范的 examples/rmbench/prepare.py。

## 3. 训练机接收

从可信来源取得压缩包，在空目录解压，接收端需有 numpy 和 h5py。把原始包与生成的索引目录放在训练节点都可见的位置。

```bash
sha256sum tape_v1.tar.zst
tar --zstd -xf tape_v1.tar.zst
(cd tape_v1 && sha256sum --quiet -c checksums.sha256)
python tape_v1/tools/resolve_paths.py --output "$PWD/tape_bound"
```

训练数据目录是 tape_bound/train。该目录包含 manifest.json、meta/tasks.jsonl 和 dataset_stats.json。若有验证集，tape_bound/val 中的清单引用同一份训练统计。解析只重建路径，不复制 HDF5。保留解压目录 tape_v1，移动后用新输出路径重新解析。解码器采用包内 tools/decode_image_bit.py，使用 manifest 所指的解码器。

可选检查在模型仓库自己的 Python 环境运行，移除采集仓库的 PYTHONPATH，使用单独的 scripts/check_piper_jepa.py（随代码仓库提供，未打进数据包）。

```bash
python /path/to/lerobot-piper/scripts/check_piper_jepa.py --jepa-root /path/to/jepa_mem-a1008 --prepared "$PWD/tape_bound"
```

这一步只核验提示文本、HDF5、归一化与图像转换。接着在 jepa_mem-a1008 里处理单相机特征。参考版 v4_moe 读取 cam_head，BERT 长度 128，动作窗口 32。通用缓存入口可能默认回退到三相机 v2，需要模型端选择支持原生单相机的生产路径。参考版 rmbench_head.py 接受匹配的 v4_head + bert 单相机缓存。不要复制腕部画面、重复偏移动作或伪造官方任务名。这里的测试不能替代真实特征、完整 Batch 和训练验证。
