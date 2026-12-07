"""Summarize the requested two-arm experiment without additional ablations."""
import json
from pathlib import Path
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    root=Path('output/combined_selection_fine');done=read(root/'COMPLETED.json')
    assert done['source_hashes_verified'] and done['rows']==8 and done['comparisons']==4
    a=read('experiments/combined_selection_fine_results.json');rows=a['metrics'];lookup={(r['scene'],r['budget'],r['method']):r for r in rows}
    lines=['<!-- COMBINED_SELECTION_FINE_START -->','## 均匀粗重建与融合选帧精细重建（2026-12-07）','',
        '按用户要求，仅比较两条完整流程：均匀选帧＋普通 TSDF，与此前冻结的最佳候选融合选帧＋精细 TSDF。room 和 desk 均用原 300 输入、320×240、TUM 已知位姿；15% / 30% 分别融合 45 / 90 帧，只跑主采样位置一次，没有额外消融或视频。','',
        '融合选帧采用 `experiments/fusion_frozen.json` 的 `ray_tau05`：均匀时间锚点初始化、输入视角重投影深度一致性覆盖、质量约束下的帧交换。此前依据 room 15% 开发结果选出该版本；四个配置统一使用它，不按场景更换算法。这个版本此前并非在所有场景和预算上都优于均匀选帧，“最佳候选”不代表普遍最优。','',
        '普通 TSDF：3 cm 体素、9 cm 截断距离；精细 TSDF：1 cm 体素、9 cm 截断距离。有效深度均截断到 4 m。不使用 Poisson 补面，也不使用输入质量控制器或回退。','',
        '评价沿用各场景原 90 个、与全部输入深度互斥的留出观测；320×240、每 4 像素采样。F-score@5cm 以各场景全 300 帧粗 TSDF 点云作代理，每个输出网格以相同种子均匀采样 15 万点。它不是几何真值，与使用不同代理参考的旧表不可直接跨表比较。这是已研究场景的组合实验，不是盲测。','',
        '|场景|预算|普通均匀 / 融合精细通过率|变化 pp|普通均匀 / 融合精细 F@5cm|变化 pp|普通均匀 / 融合精细 MAE mm|',
        '|---|---|---|---:|---|---:|---|']
    for s in ['room','desk']:
        for b in [.15,.3]:
            x,y=[lookup[s,b,m] for m in ['uniform_coarse','fusion_fine']]
            lines.append(f'|{s}|{b:.0%}|{x["holdout_within_5cm"]:.2%} / {y["holdout_within_5cm"]:.2%}|{100*(y["holdout_within_5cm"]-x["holdout_within_5cm"]):+.2f}|{x["fscore_5cm"]:.2%} / {y["fscore_5cm"]:.2%}|{100*(y["fscore_5cm"]-x["fscore_5cm"]):+.2f}|{1000*x["holdout_mae_m"]:.2f} / {1000*y["holdout_mae_m"]:.2f}|')
    lines+=['','|场景|预算|普通 / 组合覆盖率|普通 / 组合含缺失截断 MAE mm|共同覆盖普通 / 组合 MAE mm|时间块95%通过率变化区间 pp|普通 / 组合总耗时 s|组合选帧 / 重建耗时 s|',
        '|---|---|---|---|---|---|---|---|']
    for d in a['paired_pixels']:
        s,b=d['scene'],d['budget'];x,y=[lookup[s,b,m] for m in ['uniform_coarse','fusion_fine']]
        lo,hi=a['comparisons'][f'{s}_{round(b*100)}']['temporal_block_bootstrap_95_pp']
        lines.append(f'|{s}|{b:.0%}|{x["holdout_coverage"]:.2%} / {y["holdout_coverage"]:.2%}|{1000*x["clipped_mae_with_missing_m"]:.2f} / {1000*y["clipped_mae_with_missing_m"]:.2f}|{1000*d["common_mae_baseline_m"]:.2f} / {1000*d["common_mae_completed_m"]:.2f}|[{lo:+.2f}, {hi:+.2f}]|{x["total_seconds"]:.2f} / {y["total_seconds"]:.2f}|{y["selection_seconds"]:.2f} / {y["reconstruction_seconds"]:.2f}|')
    lines+=['',
        '**本轮结论：** room 两档通过率提高 +5.43 / +2.01 pp，同时 F-score 上升、普通深度误差下降。desk 15% 通过率 +0.99 pp，但时间块区间跨零，不足以确认稳定改善；desk 30% 通过率 -0.13 pp、MAE 从 45.76 升至 47.96 mm，虽 F-score 上升，也不能称为有效改善。组合在 room 有正向结果，在 desk 尚不稳定。', '',
        '通过率分母为全部有效实测像素，缺失预测算失败；普通 MAE 只统计有预测区域，含缺失指标将缺失罚 10 cm 并截断误差。时间区间以 12 个连续时间块、4000 次成对重采样计算，仅描述本录制内部变化。','',
        '**解释边界：** 这次按要求同时更换选帧和重建后端，结果只能说明整个组合相对基线的效果，不能把全部增益归给选帧。融合选帧读取候选输入构建覆盖特征；固定融合帧数不等于相同计算量。耗时为 6 CPU 线程下单次串行运行，特征每次重新计算，包含选帧和重建，不含外部评价或导出。','',
        '代码：`python run_combined_comparison.py`，归档/报告：`python summarize_combined_comparison.py`。运行前设置 `OMP_NUM_THREADS=6`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。完整结果、索引和源文件哈希保存在 `experiments/combined_selection_fine_results.json`；实际模型位于 `output/combined_selection_fine/<room或desk>/budget_<15或30>/<uniform_coarse或fusion_fine>/mesh.ply`。数据和模型由 Git ignore 排除。','', '<!-- COMBINED_SELECTION_FINE_END -->']
    path=Path('EXPERIMENTS.md');text=path.read_text(encoding='utf-8');start,end=lines[0],lines[-1];section='\n'.join(lines)
    if start in text:
        before,rest=text.split(start,1);_,after=rest.split(end,1);text=before+section+after
    else:text=text.rstrip()+'\n\n'+section+'\n'
    path.write_text(text,encoding='utf-8');print('Two-arm comparison archived.')

if __name__=='__main__':main()
