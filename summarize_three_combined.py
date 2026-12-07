# -*- coding: utf-8 -*-
"""Summarize every requested case of the full adaptive reconstruction pipeline."""
import json
from pathlib import Path
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    root=Path('output/three_combined');done=read(root/'COMPLETED.json')
    assert done['source_hashes_verified'] and done['rows']==12 and done['comparisons']==6
    a=read('experiments/three_combined_results.json');rows=a['metrics']
    lookup={(r['scene'],r['budget'],r['method']):r for r in rows}
    lines=['<!-- THREE_COMBINED_START -->','## xyz、plant、office：自适应精细重建加补面（2026-12-07）','',
        '延续 room/desk 的完整组合配置，比较“均匀选帧＋普通 TSDF”与“冻结融合选帧＋精细 TSDF＋受限 Poisson 补面”。三个已有录制分别使用原 300 输入、320×240、15% / 30% 比例（45 / 90 融合帧），主采样位置各跑一次，不增加原始帧或分辨率，不生成视频。','',
        '选帧：既有 `ray_tau05` 重投影覆盖＋质量约束帧交换，三场景共用参数。普通 TSDF 为 3 cm 体素、9 cm 截断；精细 TSDF 为 1 cm 体素、9 cm 截断。Poisson depth=9、scale=1.05、6 线程，裁剪至精细输入点包围盒，并移除距精细点云超过 6 cm 的网格顶点及关联三角形。无控制器回退、无按场景调参。','',
        '三个序列沿用上轮各 90 个外部留出深度，全部与输入互斥。使用相同位姿、相机内参和每 4 像素采样的评价射线。F@5cm 用每个输出网格固定种子均匀采样 15 万点，对比该场景全 300 帧粗 TSDF 点云；是代理参考，不是几何真值。','',
        '|场景|预算|均匀普通 / 完整组合通过率|变化 pp|均匀普通 / 完整组合 F@5cm|变化 pp|均匀普通 / 完整组合 MAE mm|',
        '|---|---|---|---:|---|---:|---|']
    for s in a['protocol']['data']['scenes']:
        for b in [.15,.3]:
            x,y=[lookup[s,b,m] for m in ['uniform_coarse','fusion_fine_completed']]
            lines.append(f'|{s}|{b:.0%}|{x["holdout_within_5cm"]:.2%} / {y["holdout_within_5cm"]:.2%}|{100*(y["holdout_within_5cm"]-x["holdout_within_5cm"]):+.2f}|{x["fscore_5cm"]:.2%} / {y["fscore_5cm"]:.2%}|{100*(y["fscore_5cm"]-x["fscore_5cm"]):+.2f}|{1000*x["holdout_mae_m"]:.2f} / {1000*y["holdout_mae_m"]:.2f}|')
    lines+=['','|场景|预算|时间块95%通过率变化区间 pp|均匀 / 组合覆盖率|均匀 / 组合含缺失截断 MAE mm|共同覆盖均匀 / 组合 MAE mm|均匀 / 组合总耗时 s|组合选帧 / TSDF / 补面耗时 s|',
        '|---|---|---|---|---|---|---|---|']
    for d in a['paired_pixels']:
        s,b=d['scene'],d['budget'];x,y=[lookup[s,b,m] for m in ['uniform_coarse','fusion_fine_completed']]
        lo,hi=a['comparisons'][f'{s}_{round(b*100)}']['temporal_block_bootstrap_95_pp']
        lines.append(f'|{s}|{b:.0%}|[{lo:+.2f}, {hi:+.2f}]|{x["holdout_coverage"]:.2%} / {y["holdout_coverage"]:.2%}|{1000*x["clipped_mae_with_missing_m"]:.2f} / {1000*y["clipped_mae_with_missing_m"]:.2f}|{1000*d["common_mae_baseline_m"]:.2f} / {1000*d["common_mae_completed_m"]:.2f}|{x["total_seconds"]:.2f} / {y["total_seconds"]:.2f}|{y["selection_seconds"]:.2f} / {y["reconstruction_seconds"]:.2f} / {y["completion_seconds"]:.2f}|')
    lines+=['',
        '**结果解读：** xyz 两档通过率 +0.73 / +0.54 pp，但普通深度误差均上升，30% 的 F-score 还下降约 1.86 pp，不能称为全面改善。plant 15% 通过率 +2.09 pp、F-score 上升，但普通误差略升；plant 30% 通过率仅 +0.18 pp，时间块区间跨零且普通误差上升，不算有效改善。office 15% / 30% 的通过率、F-score 和普通误差方向一致，通过率分别 +1.91 / +0.66 pp，后者幅度有限。本轮不能声称完整组合跨场景普遍更好。', '',
        '通过率以全部有效实测深度像素为分母，缺失算失败。普通 MAE 只统计有预测区域；增加覆盖可能同时增加困难区域误差，需结合共同覆盖 MAE 和含缺失的 10 cm 截断误差判断。区间按 12 个连续时间块、4000 次成对重采样计算，只描述本录制内部差异，非跨场景显著性证明。', '',
        '**耗时记录：** plant 15% 本次选帧墙钟记录异常长，约 2974 秒，总构建约 3034 秒；原值保留，不假定原因、不剔除，也不把本轮单次计时当稳定性能基准。该异常不改变固定索引/方法的评价口径，但严格性能比较需另做重复计时。', '',
        '这是此前已评价过的录制上的完整组合对比，不是新场景盲测，也不能把整体收益全归因于选帧。所有下降项保留。单次串行 CPU 运行，6 线程，特征每次重新计算，耗时包括选帧、TSDF 和补面，不含外部指标或模型导出；固定融合帧数不等于固定计算预算。','',
        '复现：设置 `OMP_NUM_THREADS=6`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`，运行 `python run_three_combined.py` 和 `python summarize_three_combined.py`。全部指标、逐帧计数、索引、数据清单和源文件哈希保存在 `experiments/three_combined_results.json`；模型在 `output/three_combined/<scene>/budget_<15或30>/<uniform_coarse或fusion_fine_completed>/mesh.ply`。无视频、无 PPT 修改。','', '<!-- THREE_COMBINED_END -->']
    path=Path('EXPERIMENTS.md');text=path.read_text(encoding='utf-8');start,end=lines[0],lines[-1];section='\n'.join(lines)
    if start in text:
        before,rest=text.split(start,1);_,after=rest.split(end,1);text=before+section+after
    else:text=text.rstrip()+'\n\n'+section+'\n'
    path.write_text(text,encoding='utf-8');print('All six combined-pipeline comparisons archived.')

if __name__=='__main__':main()
