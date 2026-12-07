"""Report both requested room changes against a matched freshly run control."""
import json
from pathlib import Path
from run_tum_experiments import write_json
ROOT=Path('output/room_scaling')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def main():
    completion=read(ROOT/'COMPLETED.json');assert completion['source_hashes_verified'] and completion['rows']==36 and completion['comparisons']==18
    rows=read(ROOT/'summary.json');comps=read(ROOT/'comparisons.json');paired=read(ROOT/'paired_pixels.json')
    protocol=read(ROOT/'protocol.json');checks={};views={}
    lookup={(r['setting'],r['budget'],r['phase'],r['method']):r for r in rows};assert len(lookup)==36
    for setting in ['300_320','300_640','600_320']:
        for budget in [.15,.30]:
            for phase in [0,-.25,.25]:
                key=f'{setting}_{round(100*budget)}_{phase}';folder=ROOT/setting/f'budget_{round(100*budget)}'/f'phase_{phase}'
                checks[key]=read(folder/'input_quality_checks.json')
                for method in ['baseline','controlled']:views[key+'_'+method]=read(folder/method/'per_view.json')
    write_json(Path('experiments/room_scaling_results.json'),dict(protocol=protocol,completion=completion,metrics=rows,comparisons=comps,
        common_pixel_diagnostics=paired,input_checks=checks,per_view=views,all_inputs=read(ROOT/'all_input.json'),proxy=read(ROOT/'proxy_reference.json')))
    lines=['<!-- ROOM_SCALING_START -->','## Room：原始分辨率与 600 输入帧控制实验（2026-12-07）','',
        '用户要求分别验证 RGB/深度恢复原始 640×480，以及将原视频输入总帧数增加到 600。重新运行匹配的 300 帧、320×240 对照；两项改变分别实施，未混合。选帧比例为 15% / 30%，不改变方法参数。每档三个均匀采样位置，共 18 对比较。','',
        '- `300_320`：原 300 个输入深度及位姿，320×240；融合 45 / 90 帧。',
        '- `300_640`：同一 300 个输入、同一融合索引，RGB 与深度从原始压缩包解码为 640×480；融合 45 / 90 帧。没有插值放大。',
        '- `600_320`：完整保留原 300 帧，再从剩余序列中均匀补入 300 个不同深度观测；320×240；融合 90 / 180 帧。600 候选是 300 候选的嵌套超集，均匀选出的融合帧不要求嵌套。',
        '- 三种设置共享原来的 90 个外部检验帧，全部输入排除这些深度。评价统一在 320×240、每 4 像素取样的相同观测射线上进行，避免把评价分辨率改变混入模型差异；尚未评价完整 640×480 像素上的结果。',
        '- 全部使用已知位姿、深度尺度 5000、4 m 深度上限。相机内参按分辨率缩放。固定控制器的 32 个内部检验帧、像素步长、Poisson 深度均不调整；恢复分辨率会增加内部像素数量与计算量。',
        '- 本场景此前已多次用于开发，本轮是控制变量实验，不是新场景泛化验证。无视频、无 PPT 修改。','',
        '### 主采样位置：方法收益及成本','',
        '|输入帧/分辨率|预算|融合帧|粗 TSDF / 当前方法通过率|差异 pp|粗 / 当前 F@5cm|采用阶段|粗 / 当前耗时 s|',
        '|---|---|---:|---|---:|---|---|---|']
    for setting in ['300_320','300_640','600_320']:
        for budget in [.15,.3]:
            a,b=[lookup[setting,budget,0,m] for m in ['baseline','controlled']]
            lines.append(f'|{setting}|{budget:.0%}|{a["fused_frames"]}|{a["holdout_within_5cm"]:.2%} / {b["holdout_within_5cm"]:.2%}|{100*(b["holdout_within_5cm"]-a["holdout_within_5cm"]):+.2f}|{a["fscore_5cm"]:.4f} / {b["fscore_5cm"]:.4f}|{b["selected_stage"]}|{a["total_seconds"]:.2f} / {b["total_seconds"]:.2f}|')
    lines+=['','F-score 所有设置共用同一个代理参考：600 输入、640×480 的粗 TSDF 点云。每个输出网格固定随机种子均匀采样 15 万点。参考不是几何真值；由于参考与旧实验不同，新旧 F-score 不应直接跨表比较。','',
        '### 两项输入改变分别带来什么','',
        '下表比较同一种方法改变输入前后的绝对质量变化，并列出“当前方法相对粗 TSDF 的优势”是否扩大。','',
        '|改变|预算|粗 TSDF 通过率变化 pp|当前方法通过率变化 pp|方法优势变化 pp|当前方法 F-score 变化 pp|',
        '|---|---|---:|---:|---:|---:|']
    for setting,label in [('300_640','恢复 640×480'),('600_320','输入增至 600')]:
        for budget in [.15,.3]:
            old_a,old_b=[lookup['300_320',budget,0,m] for m in ['baseline','controlled']]
            a,b=[lookup[setting,budget,0,m] for m in ['baseline','controlled']]
            da=100*(a['holdout_within_5cm']-old_a['holdout_within_5cm']);db=100*(b['holdout_within_5cm']-old_b['holdout_within_5cm'])
            lines.append(f'|{label}|{budget:.0%}|{da:+.2f}|{db:+.2f}|{db-da:+.2f}|{100*(b["fscore_5cm"]-old_b["fscore_5cm"]):+.2f}|')
    lines+=['',
        '**本轮结论：** 恢复原始分辨率没有一致收益：主位置当前方法通过率变化仅 +0.03 / -0.05 pp，F-score 也基本持平。输入增至 600 帧，在比例不变下实际融合帧数翻倍，主位置当前方法通过率提高 +4.48 / +1.01 pp，F-score 提高 +8.45 / +5.72 pp，普通深度误差也下降。但粗 TSDF 的通过率增长更大，因此当前方法相对粗 TSDF 的优势由 +4.57 / +2.56 pp 缩小至 +1.76 / +1.31 pp。增加输入帧数提升了绝对质量，没有扩大当前方法的相对优势。', '',
        '恢复分辨率的个别采样位置会改变控制器采用的阶段，并存在误差指标变差的情况，不能据单个配置声称稳定改善。600 帧配置在三个采样位置的当前方法通过率均高于对应 300 帧配置。', '',
        '### 所有采样位置与误差','',
        '|设置|预算|偏移|阶段|通过率差异 pp|时间块 95% 区间 pp|粗/当前 MAE mm|粗/当前含缺失截断 MAE mm|',
        '|---|---|---:|---|---:|---|---|---|']
    for setting in ['300_320','300_640','600_320']:
        for budget in [.15,.3]:
            for phase in [0,-.25,.25]:
                a,b=[lookup[setting,budget,phase,m] for m in ['baseline','controlled']];c=comps[f'{setting}_{round(100*budget)}_{phase}'];lo,hi=c['temporal_block_bootstrap_95_pp']
                lines.append(f'|{setting}|{budget:.0%}|{phase:+.2f}|{b["selected_stage"]}|{c["delta_pp"]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|{1000*a["holdout_mae_m"]:.2f} / {1000*b["holdout_mae_m"]:.2f}|{1000*a["clipped_mae_with_missing_m"]:.2f} / {1000*b["clipped_mae_with_missing_m"]:.2f}|')
    lines+=['','通过率分母是全部有效实测深度像素，误差小于 5 cm 算通过、缺失预测算失败。普通 MAE 只统计有预测区域；含缺失截断 MAE 将缺失罚 10 cm，并把误差截断到 10 cm。时间区间来自 12 个连续时间块、4000 次成对重采样，描述本录制内部差异，不是跨场景显著性结论。','',
        '|设置|预算|粗/当前覆盖率|共同覆盖粗/当前 MAE mm|', '|---|---|---|---|']
    for d in paired:
        a,b=[lookup[d['setting'],d['budget'],0,m] for m in ['baseline','controlled']]
        lines.append(f'|{d["setting"]}|{d["budget"]:.0%}|{a["holdout_coverage"]:.2%} / {b["holdout_coverage"]:.2%}|{1000*d["common_mae_baseline_m"]:.2f} / {1000*d["common_mae_completed_m"]:.2f}|')
    lines+=['','### 全输入粗 TSDF 参照','', '|设置|通过率|重建耗时 s|', '|---|---:|---:|']
    for r in read(ROOT/'all_input.json'):lines.append(f'|{r["setting"]}|{r["holdout_within_5cm"]:.2%}|{r["total_seconds"]:.2f}|')
    lines+=['',f'整套评估进程峰值工作集 {completion["peak_working_set_mb"]/1024:.2f} GiB，包括参考与评估，非单方法内存基准。CPU 6 线程串行运行；耗时包括未采用候选和内部检查，不含外部评价与导出；本机本轮耗时波动大，个别候选耗时 242 秒，未剔除，仅供量级参考。640×480、30%、+0.25 的 Poisson 输出出现 `bad average roots: 3` 警告；未报错中止，网格非空、顶点有限且通过指标计算，但不据此声明无几何缺陷。','',
        '本轮所有质量差异属于输入变化与重建后端，不应归功于自适应选帧。相同比例不等于相同计算预算；恢复分辨率、增加帧数都会增加资源开销。','',
        '复现：`python prepare_room_scaling.py` → `python run_room_scaling.py` → `python summarize_room_scaling.py`，运行前设置 `OMP_NUM_THREADS=6`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`。协议 `experiments/room_scaling_protocol.json`，完整归档 `experiments/room_scaling_results.json`，主位置网格在 `output/room_scaling/<setting>/budget_<15或30>/phase_0/<baseline或controlled>/mesh.ply`。原始数据和构建产物由 Git ignore 排除。','', '<!-- ROOM_SCALING_END -->']
    path=Path('EXPERIMENTS.md');text=path.read_text(encoding='utf-8');start,end='<!-- ROOM_SCALING_START -->','<!-- ROOM_SCALING_END -->';section='\n'.join(lines)
    if start in text:
        before,rest=text.split(start,1);_,after=rest.split(end,1);text=before+section+after
    else:text=text.rstrip()+'\n\n'+section+'\n'
    path.write_text(text,encoding='utf-8');print('Archived all room scaling configurations.',flush=True)

if __name__=='__main__':main()
