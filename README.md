# 资源感知的 RGB-D 关键帧选择与三维重建

本项目从带真值位姿的 RGB-D 视频中选择少量关键帧，并通过 TSDF 融合重建场景。它比较全帧、固定间隔、运动阈值和多指标自适应四种策略，输出三维结果以及质量—资源消耗评测。

## 已实现功能

- 读取和时间同步 TUM RGB-D 的 `rgb.txt`、`depth.txt`、`groundtruth.txt`。
- 根据 Freiburg 1/2/3 自动选择并缩放相机内参。
- 全帧、固定间隔、位姿运动和自适应多指标四种策略。
- 自适应指标：清晰度、有效深度比例、相机平移/旋转、深度一致三维重叠率。
- 帧数预算、最小/最大选帧间隔和图像质量门控。
- Open3D Scalable TSDF 融合、三角网格和点云导出。
- 双向点云距离、Chamfer 风格距离、5 cm 几何 F-score、时间和内存评测。
- 自动生成 CSV、JSON、点云预览和对比图。
- 不依赖外部数据的合成 RGB-D 演示与 pytest 测试。

## 安装

建议使用 Python 3.9～3.11：

```powershell
python -m pip install -r requirements.txt
```

## 立即运行演示

```powershell
python generate_demo.py --output data/demo_freiburg1 --frames 30
python main.py --data data/demo_freiburg1 --output output/demo --max-frames 30 --budget-ratio 0.30 --voxel-length 0.04 --sdf-trunc 0.12
```

仓库中已经保存了一次验证结果：`output/demo/summary.png`。在该合成序列上，自适应方法使用 9/30 帧，5 cm F-score 为 0.996；这个结果只用于验证程序，不应作为最终实验结论。

## 在 TUM RGB-D 上运行

已增加 `desk` 与 `room` 的可复现真实场景实验：每个场景在完整可同步轨迹上均匀抽取 300 帧，另留出 40 帧，分辨率 320×240。不是只使用视频开头几百帧。

```powershell
python prepare_tum.py
$env:OMP_NUM_THREADS="6"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python run_tum_experiments.py
python summarize_tum.py
python make_tum_demo.py
```

下载两份官方压缩包共约 1.13 GB，准备脚本只解出所需帧。实验包含五档预算、三种选帧策略、评分/覆盖消融、五个随机种子、40 帧留出深度检验，以及旧版选帧器的等价性和耗时对照。`make_tum_demo.py` 需要 PATH 中有 FFmpeg，并需要 OpenGL 环境（使用隐藏窗口），不要求 GPU 训练。

结果写入 `output/tum_experiments/`，32 秒演示写入 `output/tum_demo/TUM真实场景演示.mp4`。报告见 [EXPERIMENTS.md](EXPERIMENTS.md)。代理几何指标的收益具有场景差异，留出深度检验没有显示自适应方法稳定优于均匀抽帧；全帧融合仅作为代理参考。

下面的通用入口适用于已经下载的其他 TUM 序列；其中 `--max-frames` 限制的是序列开头的帧数，完整轨迹采样请使用上述准备脚本：

1. 从 TUM RGB-D 官方页面下载一个序列并解压。建议先使用体积较小且运动稳定的 `freiburg1_xyz` 或 `freiburg1_desk`。
2. 确认序列目录下存在 `rgb.txt`、`depth.txt`、`groundtruth.txt`、`rgb/` 和 `depth/`。
3. 运行：

```powershell
python main.py `
  --data data/rgbd_dataset_freiburg1_xyz `
  --output output/freiburg1_xyz `
  --max-frames 120 `
  --input-stride 1 `
  --budget-ratio 0.30
```

首次实验建议限制为 120 帧。确认流程正常后，可提高 `--max-frames`。全帧 TSDF 会作为参考，因此实际会额外执行一次全帧重建。

## 主要参数

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--budget-ratio` | 0.30 | 非全帧方法的最大帧数比例 |
| `--uniform-stride` | 4 | 兼容参数；均匀基线当前按预算等距取帧 |
| `--translation-threshold` | 0.08 m | 运动方法的平移阈值 |
| `--rotation-threshold` | 8° | 运动方法的旋转阈值 |
| `--weight-motion` | 0.40 | 自适应策略的运动权重 |
| `--weight-novelty` | 0.40 | 自适应策略的新视野权重 |
| `--weight-quality` | 0.20 | 自适应策略的图像质量权重 |
| `--score-threshold` | 0.48 | 自适应选帧阈值 |
| `--voxel-length` | 0.025 m | TSDF 体素尺寸；增大可降低资源消耗 |
| `--sdf-trunc` | 0.075 m | TSDF 截断距离 |
| `--depth-trunc` | 4.0 m | 最大有效深度 |
| `--methods` | 全部四种 | 可指定部分方法，但程序仍会建立全帧参考 |

三个权重会在程序中自动归一化。其他默认参数位于 `rgbd_keyframes/selection.py` 的 `SelectionConfig`。

## 输出结构

```text
output/<experiment>/
├── run_config.json
├── metrics.csv
├── metrics.json
├── summary.png
├── all/
├── uniform/
├── motion/
└── adaptive/
    ├── mesh.ply
    ├── point_cloud.ply
    ├── preview.png
    └── selection.json
```

`selection.json` 保存最终帧索引、时间戳和各帧的分项得分，可直接用于消融分析和绘图。

## 挑战序列与完整实验

挑战模式包含非匀速相机运动、两段运动模糊、深度空洞和深度噪声，同时生成独立的干净 `groundtruth.ply`，因此评测不会把全帧重建本身当作绝对真值：

```powershell
python generate_demo.py --output data/challenge_freiburg1 --frames 60 --profile challenge --seed 7
python run_experiments.py --data data/challenge_freiburg1 --output output/experiments
```

实验脚本自动完成 10%、15%、20%、30%、40% 五档帧预算，以及去除质量、新颖度或运动项的消融实验，输出 `budget_sweep.png`、`ablation.png` 和对应 CSV/JSON 数据。

本次验证中，自适应方法在 10% 和 15% 预算下分别获得 0.9742 和 0.9798 的 F-score，明显高于均匀抽帧的 0.9480 和 0.9629。完整分析见 `EXPERIMENTS.md`。

## 推荐实验设计

### 主实验

- 数据：`freiburg1_xyz`、`freiburg1_desk`、`freiburg1_room`，每个序列截取相同数量的帧。
- 预算比例：10%、20%、30%、40%、50%。
- 方法：uniform、motion、adaptive。
- 报告：帧数、运行时间、Chamfer 风格距离、F-score 和峰值/增量内存。

### 消融实验

分别通过 `--weight-motion 0`、`--weight-novelty 0` 或 `--weight-quality 0` 移除一个指标；程序会自动归一化剩余权重。也可以用 `--min-blur` 和 `--min-valid-depth` 比较是否启用质量门控。

### 应注意的限制

- 全帧重建只是代理参考，不等同于激光扫描真值。
- 当前实现使用数据集真值位姿，没有评估 SLAM 轨迹误差。
- 内存指标是进程 RSS 增量，容易受到 Python/Open3D 内存复用影响；正式报告最好同时记录操作系统监控值。
- TUM 的部分序列存在深度空洞和运动模糊，应报告所用序列、帧范围和参数。

## 测试

### room 新选帧器对比

```powershell
$env:OMP_NUM_THREADS="6"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python run_room_improvements.py
```

新增 `local_quality`（均匀分区内局部择优）与 `surface_coverage`（置信度加权三维覆盖、重复观测收益递减）两种方法。脚本在 room 的 15% 和 30% 预算上与 uniform、adaptive 对比，保存模型、逐帧诊断、留出指标和预热计时。结果见 `output/room_improvements/REPORT.md` 与 `EXPERIMENTS.md`。通用 `main.py --methods` 也支持这两个方法名。覆盖方法的固定参数位于 `rgbd_keyframes/coverage_selection.py` 的 `CoverageConfig`。

```powershell
python -m pytest -q
```

测试会生成一个小型 TUM 格式合成场景，验证数据读取、选帧、TSDF 重建和质量评测的完整流程。


## 非均匀运动片段验证

新增 `freiburg2_pioneer_slam3` 的自然连续低运动→高运动片段，输入 200 帧、40 帧独立留出，比较四个现有选帧器的 15% / 30% 预算。没有按结果换片段或调参。原自适应能将预算移向后半段，但全段留出通过率未胜过均匀；局部择优在 30% 预算仅提高约 0.22 个百分点。完整结果见 [EXPERIMENTS.md](EXPERIMENTS.md)。

```powershell
python scan_motion_sequences.py
python prepare_motion_clip.py
$env:OMP_NUM_THREADS="6"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python run_motion_validation.py
python make_motion_validation_demo.py
```

初次下载约 1.44 GB 官方数据包，仅解出使用帧。输出位于 `output/motion_validation/`，包括协议、全部模型、分段评价、选帧分布、场景图片和 10 秒真实片段演示。数据及输出继续由 `.gitignore` 排除。

## 离线重建质量模式：精细 TSDF 与输入质量检查

当前可保留的改进主要来自重建后端。`reconstruct_surface.py` 在相同均匀选帧预算下尝试精细 TSDF，必要时进行受观测范围限制的 Poisson 补面；用最多 32 个未融合输入深度检查候选质量，检查不通过则保留前一阶段。外部留出深度不参与决策。原 `main.py` 的默认流程不变，失败的选帧融合只保留为实验代码。

```powershell
$env:OMP_NUM_THREADS="6"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
python reconstruct_surface.py --data data/tum/rgbd_dataset_freiburg1_room_320 --output output/controlled_room15 --budget-ratio .15
```

输出包括最终 `mesh.ply`、表面采样 `point_cloud.ply`、帧索引与完整耗时 `run.json`、候选评分及回退记录 `input_quality_checks.json`。默认最多取 300 个覆盖全轨迹的输入帧。`--surface-mode fine_tsdf` 跳过补面与控制器，`--surface-mode completed` 固定执行补面，便于复现消融；这两种固定模式不提供自动回退。

控制器在 room 的 15% / 30% 档通过率改善约 4.57 / 2.56 个百分点，在 desk 改善约 1.12 / 0.89 个百分点。控制器冻结后，新增 desk2 录制的主采样位置改善约 1.87 / 1.13 个百分点，六组采样位置测试均为正。旧场景属于控制器开发检查；desk2 是新录制、相同办公区域。pioneer 长轨迹仍有误差变大的情况，30% 主位置触发回退，并无提升。不能声称普遍有效。

这是固定**融合帧数**预算下的质量选项，并非加速方案：候选可能重复融合同一批帧，还会读取额外输入深度做检查；本次控制器约 5–33 秒，原粗 TSDF 约 1–2 秒，均使用 CPU。完整消融、负结果、全帧参照、误差与耗时见 [EXPERIMENTS.md](EXPERIMENTS.md)。Poisson 和 TSDF 是既有算法，收益不应归功于原自适应选帧。

```powershell
# 新录制验证数据（约 349 MB，默认 prepare_tum 仍只准备 desk/room）
python prepare_tum.py --sequences desk2 --frames 300 --holdout 90
python run_controller_validation.py
python analyze_controller_validation.py
python make_controller_visuals.py
python summarize_reconstruction.py
```

上述完整验证命令还依赖 `prepare_reconstruction_validation.py` 准备的旧场景新观测；仅测试 desk2 可用 `python run_controller_validation.py --scenes desk2`。该脚本输出目录属于一次完整运行，重新只测部分场景会重写摘要，原模型仍保留。最终演示位于 `output/controller_validation/controlled_reconstruction_demo.mp4`；可版本化的协议与全部实验指标位于 `experiments/`。
