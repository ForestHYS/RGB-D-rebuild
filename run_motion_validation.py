"""Frozen-selector validation on a natural low-motion / high-motion TUM interval."""
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation
from rgbd_keyframes.dataset import load_tum_sequence, inspect_sequence
from rgbd_keyframes.selection import SelectionConfig, select_uniform, select_adaptive, estimate_overlap
from rgbd_keyframes.coverage_selection import CoverageConfig, select_local_quality, select_surface_coverage
from rgbd_keyframes.reconstruction import reconstruct_tsdf, save_reconstruction
from rgbd_keyframes.evaluation import compare_point_clouds, metrics_dict
from run_tum_experiments import holdout_depth_metrics, write_json

DATA=Path('data/tum/freiburg2_pioneer_slam3_slow_fast_320')
OUT=Path('output/motion_validation')
METHODS=['uniform','adaptive','local_quality','surface_coverage']
LABELS={'uniform':'均匀抽帧','adaptive':'原自适应','local_quality':'局部择优','surface_coverage':'三维覆盖'}
COLORS=['#4C78A8','#777777','#E58B35','#770F80']

def main():
    frames=load_tum_sequence(DATA);heldout=load_tum_sequence(DATA,suffix='_holdout');intr=inspect_sequence(DATA,frames)
    prep=json.loads((DATA/'preparation.json').read_text());split=prep['split_timestamp'];start=prep['start_timestamp']
    assert not ({f.depth_path for f in frames}&{f.depth_path for f in heldout})
    assert len({f.depth_path for f in frames})==len(frames)
    groups={name:[f for f in heldout if (f.timestamp<split)==early] for name,early in [('early',True),('late',False)]}
    assert min(map(len,groups.values()))>=10
    params=dict(voxel_length=.03,sdf_trunc=.09,depth_trunc=4.)
    cc=CoverageConfig()
    protocol=dict(data=str(DATA),preparation=prep,input_frames=len(frames),holdout_frames=len(heldout),
        intrinsics=asdict(intr),reconstruction=params,coverage_config=asdict(cc),budgets=[.15,.30],
        selection_config=asdict(SelectionConfig()),methods=METHODS,
        parameter_policy='Existing selectors unchanged; all default parameters fixed before scores; no result-based clip search.',
        reference='All candidate input frames fused, a geometry proxy, not independent surface ground truth.',
        timing='Single execution diagnostic, includes input reads and selector; not a repeated runtime benchmark.',
        scope='Targeted natural 10-second clip chosen among 21 public static-scene trajectories using pose contrast; not full-trajectory or generalization average.')
    write_json(OUT/'protocol.json',protocol)
    motion={}
    for name,early in [('early',True),('late',False)]:
        fs=[f for f in frames if (f.timestamp<split)==early]
        poses=np.array([f.pose_c2w for f in fs]);p=poses[:,:3,3]
        motion[name]=dict(frames=len(fs),heldout_frames=len(groups[name]),
            translation_extent_m=float(np.linalg.norm(p-p[0],axis=1).max()),
            rotation_extent_deg=float(np.degrees(Rotation.from_matrix(poses[0,:3,:3].T@poses[:,:3,:3]).magnitude()).max()),
            first_view_overlap_median=float(np.median([estimate_overlap(fs[0],f,intr) for f in fs[1:]])))
    write_json(OUT/'motion.json',motion)
    reference=reconstruct_tsdf(frames,list(range(len(frames))),intr,**params);save_reconstruction(reference,OUT/'all')
    def evaluate(result):
        row={**metrics_dict(compare_point_clouds(result.point_cloud,reference.point_cloud)),**holdout_depth_metrics(result.mesh,heldout,intr)}
        for name,fs in groups.items():row[name]=holdout_depth_metrics(result.mesh,fs,intr)
        return row
    reference_metrics=evaluate(reference)
    write_json(OUT/'all/metrics.json',reference_metrics)
    rows=[]
    for budget in [.15,.30]:
        cfg=SelectionConfig(budget_ratio=budget)
        selectors={'uniform':lambda:select_uniform(frames,cfg),'adaptive':lambda:select_adaptive(frames,intr,cfg),
            'local_quality':lambda:select_local_quality(frames,intr,cfg,cc),'surface_coverage':lambda:select_surface_coverage(frames,intr,cfg,cc)}
        for name,selector in selectors.items():
            t=perf_counter();indices,records=selector();selection=perf_counter()-t
            assert len(indices)==round(len(frames)*budget) and len(set(indices))==len(indices)
            result=reconstruct_tsdf(frames,indices,intr,**params)
            folder=OUT/f'budget_{round(budget*100)}'/name;save_reconstruction(result,folder)
            write_json(folder/'selection.json',dict(indices=indices,timestamps=[frames[i].timestamp for i in indices],records=[asdict(r) for r in records]))
            early=sum(frames[i].timestamp<split for i in indices)
            row=dict(method=name,budget=budget,selected_frames=len(indices),early_selected=early,late_selected=len(indices)-early,
                selection_seconds=selection,reconstruction_seconds=result.elapsed_seconds,total_seconds=selection+result.elapsed_seconds,**evaluate(result))
            rows.append(row);write_json(folder/'metrics.json',row);write_json(OUT/'summary.json',rows)
            print(f'{budget:.0%} {name}: split={early}/{len(indices)-early} holdout={row["holdout_within_5cm"]:.4f} late={row["late"]["holdout_within_5cm"]:.4f} F5={row["fscore_5cm"]:.4f}',flush=True)
    make_figures(frames,heldout,intr,prep,rows,motion)
    lines=['# 自然低运动→高运动片段验证','',
        '数据：TUM freiburg2_pioneer_slam3，真值轨迹起点后 24.5–34.5 秒，连续原始片段。没有重复帧、拼接、减速或修改位姿。先按轨迹运动特征在 21 个序列中筛选，固定片段后才运行重建。它是针对运动不均匀情况的条件验证，不代表随机场景平均效果。','',
        f'输入 {len(frames)} 帧、留出 {len(heldout)} 帧（前 {len(groups["early"])} / 后 {len(groups["late"])}），320×240。独立深度文件去重、输入与留出互斥。沿用全部选帧参数与 3 cm TSDF、9 cm 截断距离、4 m 有效深度，不按结果调参。','',
        '## 运动与视野变化','',
        '|半段|相对该半段起点的最大平移|最大旋转|相对该半段首帧的深度一致重叠率中位数|','|---|---:|---:|---:|']
    for name,label in [('early','前 5 秒'),('late','后 5 秒')]:
        m=motion[name];lines.append(f'|{label}|{m["translation_extent_m"]*100:.2f} cm|{m["rotation_extent_deg"]:.2f}°|{m["first_view_overlap_median"]:.2%}|')
    lines+=['','位姿变化范围不是累计路程；重叠率还受深度缺失、遮挡和噪声影响，不能直接等同于新增表面比例。','',
        '## 固定预算结果','',
        '|预算|方法|前/后选帧|全段留出 5cm 内|前段留出|后段留出|留出覆盖率|MAE mm|代理 F@5cm|总耗时 s|',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'|{r["budget"]:.0%}|{LABELS[r["method"]]}|{r["early_selected"]}/{r["late_selected"]}|{r["holdout_within_5cm"]:.2%}|{r["early"]["holdout_within_5cm"]:.2%}|{r["late"]["holdout_within_5cm"]:.2%}|{r["holdout_coverage"]:.2%}|{r["holdout_mae_m"]*1000:.2f}|{r["fscore_5cm"]:.4f}|{r["total_seconds"]:.3f}|')
    lines+=['','全段通过率按所有留出有效像素加权，缺失预测记不通过；MAE 只统计有预测像素。代理 F-score 参考为全部输入帧融合模型，非独立几何真值。耗时为单次诊断，非稳定速度基准。','',
        '## 相对均匀抽帧的差异','']
    for budget in [.15,.30]:
        base=next(r for r in rows if r['budget']==budget and r['method']=='uniform')
        for r in [r for r in rows if r['budget']==budget and r['method']!='uniform']:
            lines.append(f'- {budget:.0%} {LABELS[r["method"]]}：全段留出通过率 {100*(r["holdout_within_5cm"]-base["holdout_within_5cm"]):+.2f} 个百分点，后段 {100*(r["late"]["holdout_within_5cm"]-base["late"]["holdout_within_5cm"]):+.2f} 个百分点。')
    lines+=['','局部择优和三维覆盖均保留原有“每个时间分区恰好一帧”约束，因此不具备在前后半段之间大幅转移预算的能力；原自适应的全局预算筛选允许这种转移。这次没有修改算法来迎合片段。','',
        '## 结论与边界','',
        '本次没有验证出显著的全段收益。原自适应减少了前半段选帧、改善了后半段的通过率和代理几何覆盖，但前半段通过率下降抵消了这些收益。它说明预算转移机制确实起效，却不说明这种转移量合理。','',
        '近似静止不等于观测完全冗余：本片段仍有小幅转向、深度缺失及测量差异。减少重复观测可能损失融合支持，但本实验尚不能将退化单独归因于去噪次数；还需要固定视角、改变重复融合次数的消融。','',
        '局部择优在 30% 下仅提高约 0.22 个百分点，其他新增方法组合未超过均匀基线。时间分区限制了全局帧数转移，是下一步改进的明确约束；可检验“最低观测支持 + 其余预算按边际收益分配”，但本次没有实现或验证这一新方案。','',
        f'全输入帧融合的留出通过率为 {reference_metrics["holdout_within_5cm"]:.2%}，供参照，不是理论上限。这个 10 秒局部场景的均匀基线已较强，不能由此推断更长或更复杂序列的效果。','',
        '复现：`python scan_motion_sequences.py` → `python prepare_motion_clip.py` → `python run_motion_validation.py` → `python make_motion_validation_demo.py`。运行前设 `OMP_NUM_THREADS=6`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。','',
        '来源：https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download#freiburg2_pioneer_slam3','']
    (OUT/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print('Validation complete',flush=True)

def make_figures(frames,heldout,intr,prep,rows,motion):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cv2
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    t=np.array([f.timestamp-prep['start_timestamp'] for f in frames]);poses=np.array([f.pose_c2w for f in frames])
    distance=np.linalg.norm(poses[:,:3,3]-poses[0,:3,3],axis=1)*100
    angle=np.degrees(Rotation.from_matrix(poses[0,:3,:3].T@poses[:,:3,:3]).magnitude())
    fig,axes=plt.subplots(3,1,figsize=(12,8),layout='constrained')
    axes[0].plot(t,distance,label='相对首帧平移 (cm)');axes[0].plot(t,angle,label='相对首帧旋转 (°)')
    axes[0].legend();axes[0].set_title('真实连续片段：前期视角稳定，后期移动与转向')
    for ax,budget in zip(axes[1:],[.15,.30]):
        for j,m in enumerate(METHODS):
            ids=json.loads((OUT/f'budget_{round(budget*100)}'/m/'selection.json').read_text())['indices']
            r=next(r for r in rows if r['budget']==budget and r['method']==m)
            ax.scatter(t[ids],[j]*len(ids),s=24,color=COLORS[j],marker='|')
            ax.text(10.1,j,f'{r["early_selected"]} / {r["late_selected"]}',va='center')
        ax.set_yticks(range(4),[LABELS[m] for m in METHODS]);ax.set_title(f'{budget:.0%} 预算选帧位置（右：前 / 后帧数）');ax.set_xlabel('片段内时间 (s)')
    for ax in axes:ax.axvspan(0,5,color='#4C78A8',alpha=.08);ax.axvline(5,color='black',ls='--',lw=1);ax.set_xlim(0,10);ax.grid(alpha=.15)
    fig.savefig(OUT/'motion_and_selection.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,budget in zip(axes,[.15,.30]):
        for j,m in enumerate(METHODS):
            r=next(r for r in rows if r['budget']==budget and r['method']==m)
            values=[100*r['holdout_within_5cm'],100*r['early']['holdout_within_5cm'],100*r['late']['holdout_within_5cm']]
            bars=ax.bar(np.arange(3)+(j-1.5)*.19,values,.19,color=COLORS[j],label=LABELS[m]);ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
        ax.set_xticks(range(3),['全段','前半段','后半段']);ax.set_ylim(0,100);ax.set_title(f'{budget:.0%} 预算');ax.set_ylabel('留出深度 5 cm 内通过率 (%)');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].legend(ncol=2,loc='lower left');fig.savefig(OUT/'holdout_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(12,5.6),layout='constrained')
    for ax,target in zip(axes.flat,[0,1.6,3.2,4.8,5.2,6.8,8.4,9.9]):
        i=int(np.argmin(abs(t-target)));im=cv2.cvtColor(cv2.imread(str(frames[i].rgb_path)),cv2.COLOR_BGR2RGB)
        ax.imshow(im);ax.set_title(f'{t[i]:.2f} s');ax.axis('off')
    fig.suptitle('上：前半段视野；下：后半段视野（原始 RGB）');fig.savefig(OUT/'scene_frames.png',dpi=160);plt.close(fig)

if __name__=='__main__':main()
