# RGB-D 自适应选帧与三维重建

当前只保留两条完整流程，统一由 `main.py` 运行：

|入口名称|选帧|重建|
|---|---|---|
|`baseline`|均匀选帧|3 cm 体素普通 TSDF|
|`adaptive`|重投影覆盖与质量约束的融合选帧|1 cm 精细 TSDF＋受限 Poisson 补面|

默认参数在 [config/pipeline.json](config/pipeline.json)。两者 TSDF 截断距离均为 9 cm，深度上限 4 m，深度尺度 5000。补面固定 depth=9、scale=1.05、6 线程，裁剪到输入点包围盒，并删除距精细 TSDF 点超过 6 cm 的网格顶点及关联三角形。当前完整方法不使用质量控制器、回退或外部评价分数来选择输出。

## 安装与运行

Python 3.9 或更高版本，CPU 即可，无需训练或 GPU。

```powershell
python -m pip install -r requirements.txt
$env:OMP_NUM_THREADS="6"
$env:OPENBLAS_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"

python main.py --data data/tum/rgbd_dataset_freiburg1_room_320 --output output/room_15 --budget-ratio .15 --evaluate
python main.py --data data/tum/rgbd_dataset_freiburg1_desk_320 --output output/desk_30 --budget-ratio .30 --evaluate
```

默认比较两种方法，按时间均匀保留最多 300 个候选输入，覆盖完整同步轨迹。15% / 30% 对应 45 / 90 个融合帧。只运行一种方法可加 `--methods baseline` 或 `--methods adaptive`。

`--evaluate` 计算 F-score 和可用的外部深度指标。默认优先用 `_validation`，否则用 `_holdout` 的 RGB/depth/groundtruth 三份列表；可用 `--holdout-suffix _holdout` 指定。程序检查检验深度与输入互斥。未指定 `--evaluate` 时只重建，不读取检验集。

输入目录须包含 `rgb.txt`、`depth.txt`、`groundtruth.txt`，以及对应 RGB/uint16 深度图像。推荐提供 `intrinsics.json`。本项目采用已知相机位姿，不负责估计 SLAM 位姿。

## 数据准备

已有数据和输出不受此次清理影响。需要重新准备时：

```powershell
python prepare_tum.py --sequences room desk --frames 300 --holdout 90
python prepare_three_cases.py --protocol experiments/three_case_protocol.json
```

第一条用于 room/desk/desk2，第二条用于已有 xyz/plant/office 数据协议。均从官方原始图像做精确 2:1 降采样，准备 320×240 数据。准备脚本会按深度文件去重，保留匹配位姿，输入与留出深度互斥。

小型合成场景可用于检查安装：

```powershell
python generate_demo.py --output data/demo --frames 12 --width 80 --height 60
python main.py --data data/demo --output output/demo --budget-ratio .3
python -m pytest -q
```

## 输出与评价

每个方法目录包含 `mesh.ply`、15 万网格表面采样点的 `point_cloud.ply`、`run.json`；评价时还包含 `per_view.json`。顶层保存参数和数据索引 `protocol.json`、`summary.json`，以及两种方法的成对深度比较 `comparison.json`。

主深度指标是留出观测误差小于 5 cm 的比例，以全部有效实测像素为分母，模型缺失预测算失败。另保存 2/10 cm 阈值、覆盖率、普通 MAE、含缺失的截断 MAE 和共同覆盖 MAE。F-score@5cm 对比全输入粗 TSDF 代理参考，非独立几何真值；不同参考的实验表不可直接比较。

当前方法相对基线的提升属于选帧、精细 TSDF 和补面整个组合。补面可能提高覆盖却引入错误表面，并非所有场景或指标都会提高。选帧会访问全部候选输入、组合计算量也更高，因此相同融合帧数不等于相同计算资源。完整正负结果见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 代码结构与留档

- `main.py`：两条流程的重建、导出与评价入口。
- `rgbd_keyframes/pipeline.py`：流程编排。
- `rgbd_keyframes/fusion_selection.py`、`selection_features.py`：唯一保留的自适应融合选帧器及其输入特征。
- `rgbd_keyframes/selection.py`：均匀基线和帧预算。
- `rgbd_keyframes/reconstruction.py`、`surface_reconstruction.py`：TSDF 与受限补面。
- `rgbd_keyframes/metrics.py`、`evaluation.py`：深度检验和代理 F-score。
- `experiments/`：历史协议与文本结果，只作档案，不是额外实现入口。

2026-12-08 清理前的全部实现已提交在 Git `c381671`。旧选帧、滤波、位姿优化、质量控制器与开发脚本已从当前版本删除。历史实验文档中的旧命令须在该留档版本运行，不能直接用于当前版本；旧文档中的 `adaptive` 也可能指早期算法，以各实验说明为准。删除清单在 `experiments/cleanup_manifest.json`。

原始数据、生成模型、视频、Python 缓存与 LaTeX 构建产物继续由 `.gitignore` 排除；提案和汇报源文件保留。
