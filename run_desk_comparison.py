"""Desk: frozen uniform/adaptive/surface-coverage comparison at 15% and 30%."""
import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence, inspect_sequence
from rgbd_keyframes.selection import SelectionConfig, select_uniform, select_adaptive
from rgbd_keyframes.coverage_selection import CoverageConfig, select_surface_coverage
from rgbd_keyframes.reconstruction import reconstruct_tsdf, save_reconstruction
from rgbd_keyframes.evaluation import compare_point_clouds, metrics_dict
from run_tum_experiments import holdout_depth_metrics, write_json

METHODS=['uniform','adaptive','surface_coverage']
LABELS={'uniform':'均匀抽帧','adaptive':'原自适应','surface_coverage':'三维覆盖'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data/tum/rgbd_dataset_freiburg1_desk_320'))
    parser.add_argument('--output',type=Path,default=Path('output/desk_comparison'))
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if args.repeats<1:raise ValueError('At least one timing repeat required')
    frames=load_tum_sequence(args.data);heldout=load_tum_sequence(args.data,suffix='_holdout');intr=inspect_sequence(args.data,frames)
    assert len(frames)==300 and len(heldout)==40
    assert not ({f.depth_path for f in frames}&{f.depth_path for f in heldout})
    previous=Path('output/tum_experiments/desk')
    old_config=json.loads((previous/'run_config.json').read_text(encoding='utf-8'))
    assert asdict(intr)==old_config['intrinsics']
    params=old_config['reconstruction'];coverage=CoverageConfig();budgets=[.15,.30]
    source_files=['rgbd_keyframes/selection.py','rgbd_keyframes/coverage_selection.py','rgbd_keyframes/reconstruction.py','rgbd_keyframes/evaluation.py','run_tum_experiments.py']
    hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source_files}
    write_json(args.output/'protocol.json',dict(data=str(args.data),input_frames=300,heldout_frames=40,
        budgets=budgets,methods=METHODS,intrinsics=asdict(intr),reconstruction=params,
        selection_configs=[asdict(SelectionConfig(budget_ratio=b)) for b in budgets],coverage_config=asdict(coverage),
        source_sha256=hashes,reference=str(previous/'all/point_cloud.ply'),
        reference_type='All 300 input-frame fusion proxy, not independent geometry ground truth',
        policy='Existing algorithms unchanged; same default configuration as room; no heldout-based parameter tuning or frame selection.',
        timing=f'One warmup and {args.repeats} alternating-order repeats per budget; selection + reading/fusion/extraction, excluding evaluation/export.',
        scope='Desk is an existing evaluated sequence; transfer of the room-developed surface selector, not a completely unseen benchmark.'))
    reference=o3d.io.read_point_cloud(str(previous/'all/point_cloud.ply'))
    if not len(reference.points):raise FileNotFoundError('Missing desk reference')
    rows=[];timing=[];selections={}
    for budget in budgets:
        cfg=SelectionConfig(budget_ratio=budget)
        selectors={'uniform':lambda:select_uniform(frames,cfg),'adaptive':lambda:select_adaptive(frames,intr,cfg),
                   'surface_coverage':lambda:select_surface_coverage(frames,intr,cfg,coverage)}
        for name,selector in selectors.items():
            started=perf_counter();indices,records=selector();selection=perf_counter()-started
            assert len(indices)==len(set(indices))==round(300*budget)
            assert indices[0]==0 and indices[-1]==299
            selections[budget,name]=indices
            result=reconstruct_tsdf(frames,indices,intr,**params)
            folder=args.output/f'budget_{round(100*budget)}'/name
            save_reconstruction(result,folder)
            write_json(folder/'selection.json',dict(indices=indices,timestamps=[frames[i].timestamp for i in indices],
                       records=[asdict(r) for r in records],config=asdict(cfg),coverage_config=asdict(coverage)))
            row=dict(method=name,budget=budget,selected_frames=len(indices),selection_seconds_first_run=selection,
                reconstruction_seconds_first_run=result.elapsed_seconds,
                max_gap_seconds=float(np.diff([frames[i].timestamp for i in indices]).max()),
                **metrics_dict(compare_point_clouds(result.point_cloud,reference)),**holdout_depth_metrics(result.mesh,heldout,intr))
            for threshold in [.02,.10]:
                row[f'fscore_{round(threshold*100)}cm']=compare_point_clouds(result.point_cloud,reference,threshold=threshold).fscore_5cm
            if name in ['uniform','adaptive']:
                old_folder=previous/f'budget_{round(100*budget):02d}'/name
                old_indices=json.loads((old_folder/'selection.json').read_text())['indices']
                old_metrics=json.loads((old_folder/'metrics.json').read_text())
                row['same_indices_as_previous']=indices==old_indices
                row['previous_metric_max_difference']=max(abs(row[k]-old_metrics[k]) for k in ['fscore_5cm','chamfer_m','holdout_coverage','holdout_within_5cm','holdout_mae_m'])
                assert row['same_indices_as_previous'] and row['previous_metric_max_difference']<1e-7
            rows.append(row);write_json(folder/'metrics.json',row);write_json(args.output/'metrics.json',rows)
            print(f'desk {budget:.0%} {name}: holdout={row["holdout_within_5cm"]:.6f}, F5={row["fscore_5cm"]:.6f}, MAE={1000*row["holdout_mae_m"]:.2f}mm',flush=True)
        for repeat in range(-1,args.repeats):
            order=list(METHODS)
            if repeat%2:order.reverse()
            for name in order:
                started=perf_counter();indices,_=selectors[name]();selection=perf_counter()-started
                assert indices==selections[budget,name]
                result=reconstruct_tsdf(frames,indices,intr,**params)
                if repeat>=0:
                    timing.append(dict(budget=budget,method=name,repeat=repeat,selection=selection,reconstruction=result.elapsed_seconds,total=selection+result.elapsed_seconds))
            print(f'desk {budget:.0%} timing round {repeat} complete',flush=True)
    write_json(args.output/'timing_runs.json',timing)
    for row in rows:
        runs=[r for r in timing if r['budget']==row['budget'] and r['method']==row['method']]
        for key in ['selection','reconstruction','total']:row[key+'_seconds_median']=float(np.median([r[key] for r in runs]))
        row['total_seconds_range']=[min(r['total'] for r in runs),max(r['total'] for r in runs)]
        write_json(args.output/f'budget_{round(100*row["budget"])}'/row['method']/'metrics.json',row)
    write_json(args.output/'summary.json',rows)
    assert hashes=={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in source_files}
    summarize(args.output,rows,args.repeats)
    print('Desk comparison complete; selectors unchanged and prior baselines reproduced.',flush=True)


def summarize(output,rows,repeats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(10,4.3),layout='constrained')
    lines=['# desk：三维覆盖与原自适应对比（2026-12-07）','',
        '固定完整同步轨迹上的 300 输入帧、40 个深度互斥的留出帧、320×240 分辨率和 TUM 真值位姿。预算 15% / 30% 分别为 45 / 90 帧。TSDF 体素 3 cm、截断距离 9 cm、有效深度上限 4 m。三维覆盖沿用 room 的默认配置（8 像素采样、8 cm 覆盖体素、重复观测 tau=2、每时间分区一帧）；原自适应沿用现有默认权重。算法源文件未修改，未按本次分数调参。','',
        '|预算|方法|帧数|留出5cm通过率|留出覆盖率|MAE mm|代理F@5cm|选帧 s|重建 s|合计 s|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'|{r["budget"]:.0%}|{LABELS[r["method"]]}|{r["selected_frames"]}|{r["holdout_within_5cm"]:.2%}|{r["holdout_coverage"]:.2%}|{1000*r["holdout_mae_m"]:.2f}|{r["fscore_5cm"]:.4f}|{r["selection_seconds_median"]:.3f}|{r["reconstruction_seconds_median"]:.3f}|{r["total_seconds_median"]:.3f}|')
    lines+=['',f'耗时为预热 1 轮、交替顺序复测 {repeats} 轮的中位数，包含选帧、文件读取、融合与模型提取，不含评价和导出。','',
        '留出通过率以全部有效观测像素为分母，缺失预测记不通过；MAE 仅统计有预测的像素。F-score 以全 300 输入帧融合点云为代理参考，不是独立几何真值。','',
        '## 相对均匀抽帧','']
    for ax,budget in zip(axes,[.15,.30]):
        subset={r['method']:r for r in rows if r['budget']==budget}
        base=subset['uniform']
        for name in METHODS[1:]:
            r=subset[name]
            lines.append(f'- {budget:.0%} {LABELS[name]}：留出通过率 {100*(r["holdout_within_5cm"]-base["holdout_within_5cm"]):+.2f} 个百分点，代理 F@5cm {100*(r["fscore_5cm"]-base["fscore_5cm"]):+.2f} 个百分点，MAE {1000*(r["holdout_mae_m"]-base["holdout_mae_m"]):+.2f} mm。')
        values=[100*subset[m]['holdout_within_5cm'] for m in METHODS]
        bars=ax.bar([LABELS[m] for m in METHODS],values,color=['#4C78A8','#888888','#770F80'])
        ax.bar_label(bars,fmt='%.2f%%',padding=3);ax.set_ylim(0,100);ax.set_title(f'desk · {budget:.0%}预算');ax.set_ylabel('留出深度5cm内通过率 (%)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(output/'holdout_comparison.png',dpi=180);plt.close(fig)
    lines+=['','原自适应和均匀两档结果均复现此前选帧索引，关键质量指标差异小于 1e-7。desk 曾被用于原方法评价，因此本次属于固定配置的跨场景补充测试，不是全新的盲测；不能依据单场景结果宣称泛化或显著性。','',
        '复现：设置 OMP_NUM_THREADS=6、OPENBLAS_NUM_THREADS=1、MKL_NUM_THREADS=1，运行 `python run_desk_comparison.py`。配置、选帧记录、六组模型、质量指标及原始复测耗时保存于 `output/desk_comparison/`。','']
    (output/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':main()
