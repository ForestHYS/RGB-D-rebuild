# -*- coding: utf-8 -*-
"""Evaluate the two new selectors against fixed room baselines; no tuning on holdout."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d

from rgbd_keyframes.dataset import inspect_sequence, load_tum_sequence
from rgbd_keyframes.selection import SelectionConfig, select_uniform, select_adaptive
from rgbd_keyframes.coverage_selection import CoverageConfig, select_local_quality, select_surface_coverage
from rgbd_keyframes.reconstruction import reconstruct_tsdf, save_reconstruction
from rgbd_keyframes.evaluation import compare_point_clouds, metrics_dict
from run_tum_experiments import holdout_depth_metrics, write_json


def plot_results(output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus']=False
    rows=json.loads((output/'summary.json').read_text(encoding='utf-8'))
    methods=['uniform','adaptive','local_quality','surface_coverage']
    labels=['均匀','旧自适应','局部择优','三维覆盖']
    colors=['#4C78A8','#888888','#E58B35','#670775']
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,budget in zip(axes,[.15,.30]):
        values=[next(r for r in rows if r['method']==m and r['budget']==budget)['holdout_within_5cm']*100 for m in methods]
        bars=ax.bar(labels,values,color=colors)
        ax.bar_label(bars,fmt='%.2f%%',padding=3)
        ax.set_ylim(0,100);ax.set_title(f'room · {budget:.0%} 预算');ax.set_ylabel('留出深度 5 cm 内通过率 (%)')
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(output/'holdout_comparison.png',dpi=180);plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('data/tum/rgbd_dataset_freiburg1_room_320'))
    p.add_argument('--output',type=Path,default=Path('output/room_improvements'))
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True)
    frames=load_tum_sequence(args.data); heldout=load_tum_sequence(args.data,suffix='_holdout'); intr=inspect_sequence(args.data,frames)
    assert not ({f.depth_path for f in frames}&{f.depth_path for f in heldout})
    params={'voxel_length':.03,'sdf_trunc':.09,'depth_trunc':4.}
    coverage=CoverageConfig()
    write_json(args.output/'protocol.json',{'data':str(args.data),'input_frames':len(frames),'heldout_frames':len(heldout),
        'budgets':[.15,.30],'intrinsics':asdict(intr),'coverage_config':asdict(coverage),'reconstruction':params,
        'selection_scope':'only input frames; heldout excluded from selection and parameter fitting',
        'parameters':'defaults fixed before first measurement; room is development data, not unseen-scene validation',
        'timing':'one warmup + three alternating-order repeats; includes reading, features, selection, fusion and extraction; excludes evaluation and export'})
    reference=o3d.io.read_point_cloud('output/tum_experiments/room/all/point_cloud.ply')
    if not len(reference.points): raise RuntimeError('Missing room reference model')
    rows=[]; timing=[]
    for budget in [.15,.30]:
        cfg=SelectionConfig(budget_ratio=budget)
        selectors={'uniform':lambda:select_uniform(frames,cfg),'adaptive':lambda:select_adaptive(frames,intr,cfg),
                   'local_quality':lambda:select_local_quality(frames,intr,cfg,coverage),
                   'surface_coverage':lambda:select_surface_coverage(frames,intr,cfg,coverage)}
        for name,selector in selectors.items():
            start=perf_counter(); indices,records=selector(); selection=perf_counter()-start
            assert len(indices)==round(len(frames)*budget)
            result=reconstruct_tsdf(frames,indices,intr,**params)
            out=args.output/f'budget_{round(budget*100)}'/name
            save_reconstruction(result,out)
            write_json(out/'selection.json',{'indices':indices,'timestamps':[frames[i].timestamp for i in indices],
                'records':[asdict(r) for r in records],'config':asdict(cfg),'coverage_config':asdict(coverage)})
            row={'method':name,'budget':budget,'selected_frames':len(indices),
                'selection_seconds_first_run':selection,'reconstruction_seconds_first_run':result.elapsed_seconds,
                'max_gap_seconds':float(np.diff([frames[i].timestamp for i in indices]).max()),
                **metrics_dict(compare_point_clouds(result.point_cloud,reference)),
                **holdout_depth_metrics(result.mesh,heldout,intr)}
            for thr in [.02,.10]:row[f'fscore_{round(thr*100)}cm']=compare_point_clouds(result.point_cloud,reference,threshold=thr).fscore_5cm
            rows.append(row);write_json(out/'metrics.json',row);write_json(args.output/'metrics.json',rows)
            print(f"{budget:.0%} {name}: F5={row['fscore_5cm']:.4f}, holdout={row['holdout_within_5cm']:.4f}, coverage={row['holdout_coverage']:.4f}, gap={row['max_gap_seconds']:.2f}s",flush=True)
        for repeat in range(-1,args.repeats):
            order=list(selectors)
            if repeat%2:order.reverse()
            for name in order:
                start=perf_counter();indices,_=selectors[name]();selection=perf_counter()-start
                result=reconstruct_tsdf(frames,indices,intr,**params)
                if repeat>=0:
                    timing.append({'budget':budget,'method':name,'repeat':repeat,'selection':selection,'reconstruction':result.elapsed_seconds,'total':selection+result.elapsed_seconds})
                    write_json(args.output/'timing_runs.json',timing)
            print(f'{budget:.0%} timing round {repeat} finished',flush=True)
    for row in rows:
        runs=[r for r in timing if r['budget']==row['budget'] and r['method']==row['method']]
        row.update({f'{key}_seconds_median':float(np.median([r[key] for r in runs])) for key in ['selection','reconstruction','total']})
        row['total_seconds_range']=[min(r['total'] for r in runs),max(r['total'] for r in runs)]
    write_json(args.output/'summary.json',rows)
    plot_results(args.output)
    lines=['## room 选帧改进：局部择优与三维覆盖（2026-12-06）','',
        '固定输入 300 帧、320×240、40 留出帧、真值位姿与原 TSDF 参数。两种新增方法只读取候选输入帧。参数在首轮结果前固定，没有按留出分数搜索参数；room 已用于分析，因此本次属于开发实验，不是未见场景验证。','',
        '**local_quality**：将均匀采样锚点的中点作为分区边界，每区选一帧，首尾固定。按有效深度比例（0.55）、局部深度一致性比例（0.30）、区内清晰度排名（0.15）择优。排名替代固定清晰度上限。','',
        '**surface_coverage**：每隔 8 像素抽样，剔除深度无效或与 3×3 中值明显不一致的样本，以 8 cm 体素离散世界坐标。每帧对每个体素最多贡献一次置信度；置信度依据局部深度一致性、距离和帧质量。低跨帧支持的体素降权，按 F(S)=Σ_v w_v[1−exp(−Σ_i q_iv/2)] 的边际收益贪心选帧。每个时间分区最多一帧，首尾固定；允许重复观测但收益递减。非全局最优保证，也不保证所有评价指标必定改善。','',
        '时间分区由帧序号划分；对于本次近似均匀时间采样可限制长空档，但不是任意不规则时间戳下的硬秒数约束。','',
        '|预算|方法|代理 F@5cm|留出 5cm 内|留出覆盖率|MAE mm|最大间隔 s|选帧 s|重建 s|合计 s|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"|{r['budget']:.0%}|{r['method']}|{r['fscore_5cm']:.4f}|{r['holdout_within_5cm']:.2%}|{r['holdout_coverage']:.2%}|{1000*r['holdout_mae_m']:.2f}|{r['max_gap_seconds']:.2f}|{r['selection_seconds_median']:.3f}|{r['reconstruction_seconds_median']:.3f}|{r['total_seconds_median']:.3f}|")
    lines+=['','耗时为预热 1 轮、交替顺序复测 3 轮的中位数，包括候选读取与特征提取，不含评价、导出和绘图。MAE 仅计算有预测像素；留出通过率对全部有效观测像素计算，缺失记为不通过。代理参考为同一批 300 输入帧融合模型，非独立真值。','']
    for budget in [.15,.30]:
        subset={r['method']:r for r in rows if r['budget']==budget}
        for name in ['local_quality','surface_coverage']:
            d=subset[name]['holdout_within_5cm']-subset['uniform']['holdout_within_5cm']
            f=subset[name]['fscore_5cm']-subset['uniform']['fscore_5cm']
            lines.append(f"- {budget:.0%} {name} 相对均匀：留出通过率 {100*d:+.2f} 个百分点，代理 F@5cm {100*f:+.2f} 个百分点。")
    lines+=['','上述差异来自各方法完整组合，尚未分别消融时间分区、置信度及重复观测收益，不能单独归因于某一项。两档预算共用固定配置；仍需未用于开发的真实序列检验。','',
        '来源：[Vox-Fusion 的新增体素与最大间隔关键帧策略](https://arxiv.org/html/2210.15858#S3.SS3)。本实现借鉴覆盖思想，凹函数重复观测目标与分区约束为本项目的改造，未复现其神经重建后端。','',
        '复现：`python run_room_improvements.py`；详细数据、模型与选帧记录位于 `output/room_improvements/`。PPT 未修改。']
    report='\n'.join(lines)+'\n'
    (args.output/'REPORT.md').write_text(report,encoding='utf-8')
    target=Path('EXPERIMENTS.md'); previous=target.read_text(encoding='utf-8').split('\n<!-- ROOM_IMPROVEMENTS -->')[0]
    target.write_text(previous.rstrip()+'\n\n<!-- ROOM_IMPROVEMENTS -->\n'+report,encoding='utf-8')
    print('Room comparison and report complete',flush=True)


if __name__=='__main__':main()
