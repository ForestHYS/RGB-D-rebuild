"""Report completed adaptive/fine pipeline beside the two prior arms."""
import json
from pathlib import Path
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    a=read('experiments/combined_completion_results.json');assert len(a['metrics'])==4
    old={(r['scene'],r['budget'],r['method']):r for r in a['prior_metrics']}
    lines=['<!-- COMBINED_COMPLETION_START -->','## 自适应精细重建加受限补面（2026-12-07）','',
        '补全上一节未加入的 Poisson 阶段，比较原均匀粗 TSDF、融合选帧精细 TSDF、融合选帧精细 TSDF 加补面。四个配置全部补跑，不挑场景或更改参数。仍使用原 300 帧、320×240、15% / 30% 比例和各场景原 90 个外部检验帧。','',
        '选帧沿用冻结的 `ray_tau05`。重新计算选帧和精细 TSDF，并断言选中索引与上一节完全相同、精细网格顶点与上一节一致。补面沿用既有配置：TSDF 1 cm 体素、9 cm 截断；Poisson depth=9、scale=1.05、6 线程；裁剪至输入点包围盒，再移除距精细 TSDF 点云超过 6 cm 的顶点及关联三角形。不使用外部检验分数调参，也不按分数切换输出。','',
        '|场景|预算|原基线通过率|自适应精细通过率|加补面通过率|补面组合相对基线 pp|补面额外变化 pp|',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in a['metrics']:
        s,b=r['scene'],r['budget'];base=old[s,b,'uniform_coarse'];fine=old[s,b,'fusion_fine'];c=a['comparisons'][f'{s}_{round(b*100)}']
        lines.append(f'|{s}|{b:.0%}|{base["holdout_within_5cm"]:.2%}|{fine["holdout_within_5cm"]:.2%}|{r["holdout_within_5cm"]:.2%}|{c["vs_uniform_coarse"]["delta_pp"]:+.2f}|{c["vs_fusion_fine"]["delta_pp"]:+.2f}|')
    lines+=['','|场景|预算|基线 / 精细 / 补面 F@5cm|基线 / 精细 / 补面 MAE mm|基线 / 精细 / 补面覆盖率|补面组合总耗时 s|',
        '|---|---|---|---|---|---:|']
    for r in a['metrics']:
        s,b=r['scene'],r['budget'];base=old[s,b,'uniform_coarse'];fine=old[s,b,'fusion_fine'];v=[base,fine,r]
        lines.append(f'|{s}|{b:.0%}|'+ ' / '.join(f'{x["fscore_5cm"]:.2%}' for x in v)+'|'+' / '.join(f'{1000*x["holdout_mae_m"]:.2f}' for x in v)+'|'+' / '.join(f'{x["holdout_coverage"]:.2%}' for x in v)+f'|{r["total_seconds"]:.2f}|')
    lines+=['','|场景|预算|相对基线时间块95%区间 pp|相对精细时间块95%区间 pp|共同覆盖基线 / 补面 MAE mm|基线 / 补面含缺失截断 MAE mm|',
        '|---|---|---|---|---|---|']
    for r,d in zip(a['metrics'],a['paired_pixels']):
        s,b=r['scene'],r['budget'];c=a['comparisons'][f'{s}_{round(b*100)}'];base=old[s,b,'uniform_coarse']
        intervals=['['+', '.join(f'{x:+.2f}' for x in c[name]['temporal_block_bootstrap_95_pp'])+']' for name in ['vs_uniform_coarse','vs_fusion_fine']]
        lines.append(f'|{s}|{b:.0%}|{intervals[0]}|{intervals[1]}|{1000*d["common_mae_baseline_m"]:.2f} / {1000*d["common_mae_completed_m"]:.2f}|{1000*base["clipped_mae_with_missing_m"]:.2f} / {1000*r["clipped_mae_with_missing_m"]:.2f}|')
    lines+=['',
        '**结果：** 补面使四个配置的通过率均高于仅精细 TSDF。room 15% 的组合相对原基线 +7.09 pp、F-score 从 80.93% 到 87.04%，普通 MAE 从 54.46 降到 52.08 mm；但相对未补面的精细结果 MAE 变差。room 30% +2.63 pp、desk 15% +1.26 pp。desk 30% 相对原基线 -0.02 pp，仍基本持平且误差变差，不能称为改善。补面相对精细 TSDF 的 F-score 只在 room 15% 上升，另三组下降；因此它提高通过率，但不是所有指标上的最佳版本。', '',
        '通过率仍以全部有效实测深度像素为分母、缺失预测算失败。补面增加覆盖但可能引入错误表面，普通 MAE 只统计有预测区域，必须同时看通过率、共同覆盖误差和含缺失截断误差。F-score 与上一节使用同一个全 300 帧粗 TSDF 代理参考、相同随机种子的 15 万网格表面采样点，不是几何真值。','',
        '“最好”取决于评价目标，不能保证补面在每项误差上都更好。这里报告固定完整流程的全部结果，任何按本轮外部指标挑选的版本都只能是事后最佳配置，不应包装为自动选择或新数据上的保证。增益属于组合流程，不能全部归因于选帧。','',
        '本轮补面组合重新构建特征、精细 TSDF 和补面；总耗时包括这些阶段，排除外部评价及导出。旧基线和不补面指标原样复用，未把缓存当零成本或把新旧时长当作严格重复计时基准。','',
        '复现：设置 `OMP_NUM_THREADS=6`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1` 后，运行 `python run_combined_completion.py` 和 `python summarize_combined_completion.py`。完整记录 `experiments/combined_completion_results.json`；模型 `output/combined_selection_completed/<room或desk>/budget_<15或30>/mesh.ply`。无视频、无 PPT 修改。','', '<!-- COMBINED_COMPLETION_END -->']
    path=Path('EXPERIMENTS.md');text=path.read_text(encoding='utf-8');start,end=lines[0],lines[-1];section='\n'.join(lines)
    if start in text:
        before,rest=text.split(start,1);_,after=rest.split(end,1);text=before+section+after
    else:text=text.rstrip()+'\n\n'+section+'\n'
    path.write_text(text,encoding='utf-8');print('Completion experiment archived.')

if __name__=='__main__':main()
