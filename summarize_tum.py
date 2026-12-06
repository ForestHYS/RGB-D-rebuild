"""Build figures and a Chinese report from the saved, unmodified TUM measurements."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'output' / 'tum_experiments'
COLORS = {'uniform': '#4C78A8', 'motion': '#D98B39', 'adaptive': '#670775'}
LABELS = {'uniform': '均匀抽帧', 'motion': '运动阈值', 'adaptive': '自适应'}
plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei'], 'axes.unicode_minus': False,
                     'font.size': 11, 'savefig.dpi': 170})


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '|' + '|'.join(['---'] * len(headers)) + '|'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def main():
    summary = {}
    for name in ['desk', 'room']:
        folder = OUT / name
        summary[name] = {key: read(folder / filename) for key, filename in {
            'config': 'run_config.json', 'rows': 'metrics.json', 'all': 'all/metrics.json',
            'timing': 'timing_summary.json', 'equivalence': 'optimization_equivalence.json'}.items()}
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    for metric, label, filename in [('fscore_5cm', '代理 F-score @ 5 cm', 'budget_sweep.png'),
                                   ('holdout_within_5cm', '留出视角：5 cm 内有效像素比例', 'heldout_sweep.png')]:
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 3.9), sharey=True, layout='constrained')
        for ax, (name, data) in zip(axes, summary.items()):
            for method in COLORS:
                rows = [r for r in data['rows'] if r['kind'] == 'budget' and r['method'] == method]
                ax.plot([r['budget'] * 100 for r in rows], [r[metric] for r in rows], '-o',
                        label=LABELS[method], color=COLORS[method], linewidth=2)
            ax.set(title=f'TUM fr1/{name}', xlabel='输入 300 帧中的融合预算 (%)', xticks=[10, 15, 20, 30, 40], ylim=(.58, 1))
            ax.grid(alpha=.18)
        axes[0].set_ylabel(label); axes[1].legend(loc='lower right')
        fig.savefig(OUT / filename); plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(11.4, 4.4), layout='constrained')
    for ax, name in zip(axes, summary):
        for y, method in enumerate(COLORS):
            selection = read(OUT / name / 'budget_15' / method / 'selection.json')
            timestamps = np.array(selection['timestamps']) - summary[name]['config']['preparation']['first_timestamp']
            ax.scatter(timestamps, [y] * len(timestamps), marker='|', s=150, color=COLORS[method])
        ax.set(title=f'TUM fr1/{name}，15% 预算的实际选帧', xlabel='原序列经过时间 (s)',
               yticks=[0, 1, 2], yticklabels=list(LABELS.values()), ylim=(-.6, 2.6))
        ax.grid(axis='x', alpha=.15)
    fig.savefig(OUT / 'selection_timeline.png'); plt.close(fig)

    report = ['## TUM 真实场景补充实验（2026-12-06）',
              '本节在固定参数下扩展到公开实拍场景 `freiburg1_desk` 与 `freiburg1_room`。'
              '没有依据测试结果重新调整评分权重。结果显示：桌面场景的代理几何指标有收益，但房间场景与独立留出观测未出现稳定优势，不能把合成实验结论直接推广。',
              '### 数据与可复现设置',
              '官方数据先按 RGB–深度、RGB–位姿时间差不超过 30 ms 同步，再在整个可同步轨迹上等间隔保留 300 帧作为输入，'
              '包含首尾有效帧；另取 40 帧独立留出观测。两组深度文件互不重叠。完整轨迹指同步后有可用深度和位姿的范围，并非截取视频开头 300 帧；'
              '缺少匹配观测的原始首尾时间段不参与实验。',
              table(['序列', '同步后可用帧', '输入 / 留出帧', '有效轨迹跨度', '320×240 相机内参'], [
                  [name, data['config']['preparation']['synchronized_available'], '300 / 40',
                   f"{data['config']['preparation']['duration_seconds']:.2f} s", 'fx=fy=262.5，cx=159.75，cy=119.75'] for name, data in summary.items()]),
              '- 输入从 640×480 精确抽取偶数行列到 320×240，RGB 与 uint16 深度采用相同采样，不对深度做双线性混合。按 TUM 官方建议，对预注册深度使用 ROS 默认内参并缩放一半；不再去畸变。深度比例 5000，官方深度尺度校正不重复施加。\n'
              '- 使用 TUM 提供的运动捕捉位姿（30 ms 内最近邻），不进行 SLAM 位姿估计或插值。所有方法使用相同输入与位姿。\n'
              '- TSDF 体素 3 cm、截断距离 9 cm、深度上限 4 m；评价点云按 3 cm 体素下采样。参数与原合成实验不同，因此不直接跨实验比较绝对耗时。\n'
              '- 预算 10%、15%、20%、30%、40%，对应 30、45、60、90、120 帧上限；比较 uniform、motion、adaptive。随机基线在 15% 预算下运行种子 0–4，共 5 次，均保留首尾帧。\n'
              '- 评分权重 0.4/0.4/0.2、质量门控与覆盖效用沿用原实现。消融关闭相应评分项后，剩余权重重新归一化到和为 1。',
              '### 两类指标分别回答什么问题',
              '1. **代理几何一致性**：参考模型由同一批 300 输入帧融合得到，不是独立几何真值。'
              'F-score 是准确率与完整率的调和平均，同时报告 2/5/10 cm 阈值和平均双向最近邻距离。它衡量稀疏重建与全输入模型的一致性，可能偏向共享观测。\n'
              '2. **留出深度观测一致性**：将各模型投影到 40 个未参与融合的相机视角，每隔 4 像素取一条射线。'
              '观测深度有效范围为 0.05–4 m；“5 cm 内比例”分母是全部有效观测像素，未渲染到表面的像素记为不通过。'
              '覆盖率也使用该分母；MAE 只在有预测的像素上计算，必须与覆盖率一起解读。'
              '这是独立于融合帧的观测检验，但相邻帧仍相关，传感器噪声与位姿误差依然存在，不能称为独立几何真值或统计泛化检验。',
              '### 预算扫描']

    for name, data in summary.items():
        report += [f'**{name}**', table(['预算', '方法', '实际帧数', 'F@2cm', 'F@5cm', 'F@10cm', '平均双向距离 mm', '留出 5cm 内比例'], [
            [f"{r['budget']:.0%}", r['method'], r['selected_frames'], f"{r['fscore_2cm']:.4f}", f"{r['fscore_5cm']:.4f}",
             f"{r['fscore_10cm']:.4f}", f"{r['chamfer_m']*1000:.2f}", f"{r['holdout_within_5cm']:.4f}"]
            for r in data['rows'] if r['kind'] == 'budget'])]
    report += ['![真实序列预算扫描](output/tum_experiments/budget_sweep.png)',
               '![留出视角检验](output/tum_experiments/heldout_sweep.png)',
               '![完整有效轨迹上的选帧分布](output/tum_experiments/selection_timeline.png)',
               '### 15% 预算：代理指标与留出检验',
               table(['场景', '方法', '代理 F@5cm', '留出覆盖率', '留出 5cm 内比例', '覆盖像素 MAE mm'], [
                   [name, r['method'], f"{r['fscore_5cm']:.4f}", f"{r['holdout_coverage']:.4f}",
                    f"{r['holdout_within_5cm']:.4f}", f"{r['holdout_mae_m']*1000:.2f}"]
                   for name, data in summary.items() for r in [data['all']] + [r for r in data['rows'] if r['kind'] == 'budget' and r['budget'] == .15]]),
               'desk 的自适应代理 F@5cm 为 0.9169，比均匀抽帧 0.8567 高 **6.02 个百分点**；平均双向距离也改善。'
               '但留出 5cm 内比例从 0.8464 降到 0.8229，下降 **2.35 个百分点**。'
               'room 的代理 F@5cm 从 0.8288 降到 0.8126，下降 **1.61 个百分点**；留出比例从 0.7639 降到 0.6659，下降 **9.81 个百分点**。'
               '因此“更接近全帧模型”与“更符合留出观测”并不等价。两个场景的所有预算中，自适应的留出比例都未超过均匀抽帧。',
               '### 消融与随机基线',
               table(['场景', '变体', '代理 F@5cm', '留出 5cm 内比例'], [
                   [name, r['method'], f"{r['fscore_5cm']:.4f}", f"{r['holdout_within_5cm']:.4f}"]
                   for name, data in summary.items() for r in data['rows'] if r['kind'] == 'ablation' or (r['kind'] == 'budget' and r['budget'] == .15 and r['method'] == 'adaptive')])]
    report += [table(['场景', '随机 5 种子 F@5cm 均值 ± 样本标准差', '随机留出比例均值 ± 样本标准差'], [
        [name, *[f"{np.mean(values):.4f} ± {np.std(values, ddof=1):.4f}" for values in
                  [[r[key] for r in data['rows'] if r['kind'] == 'random'] for key in ['fscore_5cm', 'holdout_within_5cm']]]]
        for name, data in summary.items()]),
        '`no_quality` 同时关闭质量评分和质量门控；`no_novelty` 关闭新颖度评分；`no_motion_score` 仅关闭运动评分，保留预算阶段的位姿覆盖；'
        '`score_only` 保留原评分及候选门控，直接取分数最高的帧并保留首尾，去掉预算阶段的位姿/时间覆盖。'
        '这些变体仍存在信息耦合，不是彻底删除相关信息的严格解耦。原合成实验中剩余权重也经过归一化；旧汇报备注中“没有重新归一化”的文字已纠正。',
        'desk 去掉覆盖后的代理 F@5cm 从 0.9169 降到 0.8584；room 变化很小（0.8126→0.8120）。'
        'room 去掉运动评分反而得到 0.8595，去掉质量评分/门控得到 0.8421，均超过完整方法；但留出观测仍不及均匀抽帧。'
        '这支持固定权重在跨场景使用时可能失配的解释，尚不能据此宣称新权重泛化有效。随机基线的标准差只描述抽样波动，不是跨场景置信区间。',
        '### 优化等价性与真实序列耗时',
        '以提交 `40e586d` 的旧选帧器为对照，在两个场景的五档预算上检查关键帧索引和逐帧评分字段，10 组均完全一致。'
        '缓存和增量更新保持本次输出，同时将贪心距离计算从 O(NK²) 降到 O(NK)。',
        '同一进程预热 1 轮，交替正序/逆序复测 5 次，报告中位数。选帧包含候选图像读取与评分；重建包含所选图像读取、融合、点云和网格提取。'
        '数据加载、指标计算、导出和演示渲染不计入。合计按每次运行相加再取中位数，因此不要求两列中位数之和精确等于合计。',
        table(['场景', '方法', '帧数', '选帧 s', '重建 s', '合计 s', '合计范围 s'], [
            [name, r['method'], r['selected_frames'], f"{r['selection_seconds_median']:.3f}", f"{r['reconstruction_seconds_median']:.3f}",
             f"{r['total_seconds_median']:.3f}", f"{r['total_seconds_min']:.3f}–{r['total_seconds_max']:.3f}"] for name, data in summary.items() for r in data['timing']])]
    for name, data in summary.items():
        times = {r['method']: r for r in data['timing']}
        before = times['adaptive_before']; after = times['adaptive_after']; full = times['all']
        report += [f"{name}：优化后选帧耗时降低 {1-after['selection_seconds_median']/before['selection_seconds_median']:.1%}，"
                   f"选帧与重建合计降低 {1-after['total_seconds_median']/before['total_seconds_median']:.1%}。"
                   f"但当前合计 {after['total_seconds_median']:.3f} s，相对全 300 帧 {full['total_seconds_median']:.3f} s，"
                   f"耗时比为 {after['total_seconds_median']/full['total_seconds_median']:.2f} 倍。"]
    env = summary['desk']['config']['environment']
    report += [f"运行环境：Python {env['python'].split()[0]}，Open3D {env['open3d']}，OpenCV {env['opencv']}，NumPy {env['numpy']}；"
               f"{env['cpu_logical']} 逻辑核，内存 {env['memory_gb']:.1f} GB；OMP_NUM_THREADS=6，OPENBLAS_NUM_THREADS=1，MKL_NUM_THREADS=1。"
               '本轮没有 GPU 训练。RSS 增量不是峰值，本节不把它当作内存节约证据。',
               '### 可播放演示与当前结论',
               '演示由项目实际 RGB-D 输入和保存的 15% 自适应选帧记录重新逐帧 TSDF 融合生成，随后旋转展示真实网格。'
               '每个场景 12 秒过程回放 + 4 秒旋转，共 32 秒，1280×720、25 fps、H.264。视频是压缩时间轴的离线回放，不代表实时性能；'
               '模型没有视觉修补。对比截图统一视角和坐标范围。',
               '[合并演示视频](output/tum_demo/TUM真实场景演示.mp4) · [desk](output/tum_demo/tum_desk_demo.mp4) · [room](output/tum_demo/tum_room_demo.mp4)',
               '同场景、同相机视角下的实际模型比较：左为全部 300 输入帧，中为均匀 45 帧，右为自适应 45 帧。视觉比较展示结构与缺失，局部差异仍以量化指标判断。',
               '![desk 同视角模型比较](output/tum_demo/desk_comparison.png)\n\n![room 同视角模型比较](output/tum_demo/room_comparison.png)',
               '![desk 实际输入与重建](output/tum_demo/desk_poster.png)\n\n![room 实际输入与重建](output/tum_demo/room_poster.png)',
               '- **已确认**：系统可在低分辨率真实序列上完成整段有效轨迹的选帧、融合、评价和视频演示；desk 的代理几何指标受益，旧选帧器的计算开销显著降低。\n'
               '- **尚未支持**：自适应选帧在真实场景全面优于均匀抽帧，或减少融合帧数就能降低总耗时。当前留出深度检验更支持均匀基线。\n'
               '- **下一步优先**：以均匀覆盖为保底、只替换少量低质量帧；用“新可见表面增量”替代仅凭相机运动的奖励；在独立验证序列调权重并在未用场景复测。先改善留出一致性，再增加复杂度。\n'
               '- **研究边界**：仅两个实拍场景、固定采样方式与真值位姿，无动态场景、位姿误差、独立扫描真值和多机器计时验证。消融中的更好分数是诊断结果，不能直接当作经过独立验证的新方法。',
               '### 复现与原始记录',
               '```powershell\npython prepare_tum.py\n$env:OMP_NUM_THREADS="6"\n$env:OPENBLAS_NUM_THREADS="1"\n$env:MKL_NUM_THREADS="1"\npython run_tum_experiments.py\npython summarize_tum.py\npython make_tum_demo.py\n```',
               '下载约 1.13 GB 压缩数据；`prepare_tum.py` 只提取需要的 340 帧/场景。原始包 SHA-256、时间戳、输入与留出索引记录于各数据目录的 `preparation.json`。'
               '`output/tum_experiments/<scene>/` 保留所有模型、选帧记录、参数、逐轮耗时与指标；`summary.json` 汇总用于绘图与汇报。'
               '数据和生成文件被 Git 忽略，代码、测试与本报告保留在仓库。',
               '数据来源：[TUM RGB-D 下载页](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download)，'
               '[格式与相机内参说明](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)。']
    target = ROOT / 'EXPERIMENTS.md'
    existing = target.read_text(encoding='utf-8').split('\n<!-- TUM_REAL_RESULTS -->')[0]
    target.write_text(existing.rstrip() + '\n\n<!-- TUM_REAL_RESULTS -->\n' + '\n\n'.join(report) + '\n', encoding='utf-8')
    print(f'Wrote {target} and figures in {OUT}')


if __name__ == '__main__':
    main()
