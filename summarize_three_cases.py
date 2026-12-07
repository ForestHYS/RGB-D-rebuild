"""Archive all frozen three-sequence results, including fallbacks and regressions."""
from pathlib import Path
import json
import argparse
from run_tum_experiments import write_json

ROOT = Path('output/three_case_validation')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    global ROOT
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--archive',type=Path,default=Path('experiments/three_case_results.json'))
    parser.add_argument('--section',default='THREE_CASE_VALIDATION')
    parser.add_argument('--title',default='冻结方法新增三个序列验证（2026-12-07）')
    args=parser.parse_args();ROOT=args.output
    completed = read(ROOT / 'COMPLETED.json')
    assert completed['source_hashes_verified']
    assert completed['rows'] == 36 and completed['comparisons'] == 18
    protocol = read(ROOT / 'protocol.json')
    rows = read(ROOT / 'summary.json')
    comparisons = read(ROOT / 'comparisons.json')
    paired = read(ROOT / 'paired_pixels.json')
    references = read(ROOT / 'all300_reference.json')
    settings = protocol['experiment']
    checks, views = {}, {}
    lookup = {(r['scene'], r['budget'], r['phase'], r['method']): r for r in rows}
    assert len(lookup) == 36
    for scene in settings['scenes']:
        for budget in settings['budgets']:
            for phase in settings['phases']:
                key = f'{scene}_{round(100*budget)}_{phase}'
                folder = ROOT / scene / f'budget_{round(100*budget)}' / f'phase_{phase}'
                assert read(folder / 'done.json')['completed']
                checks[key] = read(folder / 'input_quality_checks.json')
                for method in ['baseline', 'controlled']:
                    views[key + '_' + method] = read(folder / method / 'per_view.json')
                    assert len(views[key + '_' + method]) == 90
    archive = dict(protocol=protocol, completion=completed, metrics=rows,
                   comparisons=comparisons, common_pixel_diagnostics=paired,
                   all300_reference=references, input_checks=checks, per_view=views)
    write_json(args.archive, archive)
    lines = [
        f'<!-- {args.section}_START -->',
        '## '+args.title, '',
        '本轮只增加实验，不修改选帧器、重建方法或控制器参数，不生成视频。方法基于 Git `5de8e51`；在下载图像和查看结果前固定三个序列及实验协议。全部配置与失败、回退记录保留，不按结果更换序列。', '',
        '### 数据与协议', '',
        '- 序列与选择依据：'+ '；'.join(f'`{name}`: {spec["purpose"]}' for name,spec in settings['scenes'].items())+'。',
        '- 每个序列先按原始 RGB/深度/已知位姿时间戳关联，再对深度文件去重，从完整同步轨迹均匀取 300 个输入、90 个互斥外部留出帧；分辨率 320×240。32 个内部检验深度只能来自未融合的输入，不访问外部留出帧。',
        '- 两档预算融合 45 / 90 帧，比较同一均匀选帧结果下的原 TSDF 与冻结控制器。每档都检查原采样位置与内部采样点偏移 ±1/4 间隔，首尾和帧数不变，共 18 对实验。',
        '- Freiburg 1/2 延用先前注册 RGB-D 的 ROS 默认内参；Freiburg 3 按官方已去畸变图像内参缩放。内参选择在本轮下载/评估前写入协议，两种方法使用相同相机参数。深度尺度 5000，上限 4 m；不额外矫正深度尺度。',
        '- 主指标是留出深度误差小于 5 cm 的比例，以全部有效实测像素为分母，缺失预测计失败。另记录 2/10 cm 阈值、覆盖率、普通 MAE、含缺失的 10 cm 截断 MAE、共同覆盖像素误差、代理 F-score 和实际耗时。', '',
        '|序列|同步轨迹长度 s|输入/留出帧|', '|---|---:|---:|']
    for scene, manifest in protocol['datasets'].items():
        lines.append(f'|{scene}|{manifest["duration_seconds"]:.1f}|{manifest["input_count"]} / {manifest["holdout_count"]}|')
    lines += ['', '### 主采样位置结果', '',
              '|序列|预算|原/新 5cm 通过率|变化 pp|采用阶段|原/新耗时 s|',
              '|---|---|---|---:|---|---|']
    for scene in settings['scenes']:
        for budget in settings['budgets']:
            a, b = [lookup[scene, budget, 0, method] for method in ['baseline', 'controlled']]
            delta = 100 * (b['holdout_within_5cm'] - a['holdout_within_5cm'])
            lines.append(f'|{scene}|{budget:.0%}|{a["holdout_within_5cm"]:.2%} / {b["holdout_within_5cm"]:.2%}|{delta:+.2f}|{b["selected_stage"]}|{a["total_seconds"]:.2f} / {b["total_seconds"]:.2f}|')
    lines += ['', '`baseline` 表示回退，收益为零且已付出尝试候选的计算成本；`fine_tsdf` 为精细 TSDF；`completed` 为精细 TSDF 加有限支撑补面。任何正收益都属于重建后端，不能归因于原自适应选帧。', '',
              '### 全部采样位置：不只保留最好结果', '',
              '|序列|预算|采样偏移|阶段|变化 pp|成对时间块 95% 区间 pp|普通 MAE 变化 mm|',
              '|---|---|---:|---|---:|---|---:|']
    for scene in settings['scenes']:
        for budget in settings['budgets']:
            for phase in settings['phases']:
                a, b = [lookup[scene, budget, phase, method] for method in ['baseline', 'controlled']]
                comp = comparisons[f'{scene}_{round(100*budget)}_{phase}']
                lo, hi = comp['temporal_block_bootstrap_95_pp']
                lines.append(f'|{scene}|{budget:.0%}|{phase:+.2f}|{b["selected_stage"]}|{comp["delta_pp"]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|{1000*(b["holdout_mae_m"]-a["holdout_mae_m"]):+.2f}|')
    positive = sum(c['delta_pp'] > 1e-6 for c in comparisons.values())
    negative = sum(c['delta_pp'] < -1e-6 for c in comparisons.values())
    fallback = sum(r['method'] == 'controlled' and r['selected_stage'] == 'baseline' for r in rows)
    lines += ['', f'18 对中，通过率上升 {positive} 对、下降 {negative} 对、持平 {18-positive-negative} 对；控制器回退 {fallback} 对。这只是方向计数，不等于每个正值都构成有实际意义的改善。', '',
              '区间使用 12 个连续时间块、4000 次成对重采样，未把像素当独立样本；反映录制内差异，不能当作跨环境显著性结论，也没有做多重比较校正。区间跨零或误差变差的配置不应称为全面稳定改善。', '',
              '|序列|预算|三个采样位置变化范围 pp|普通 MAE 变差的配置数|', '|---|---|---:|---:|']
    for scene in settings['scenes']:
        for budget in settings['budgets']:
            deltas = [comparisons[f'{scene}_{round(100*budget)}_{phase}']['delta_pp'] for phase in settings['phases']]
            worse = sum(lookup[scene, budget, phase, 'controlled']['holdout_mae_m'] > lookup[scene, budget, phase, 'baseline']['holdout_mae_m'] + 1e-9 for phase in settings['phases'])
            lines.append(f'|{scene}|{budget:.0%}|{min(deltas):+.2f} ～ {max(deltas):+.2f}|{worse} / 3|')
    stages = {r['selected_stage'] for r in rows if r['method'] == 'controlled'}
    if stages == {'fine_tsdf'}:
        lines += ['', '**本轮归因：18 组最终全部采用精细 TSDF，没有一组保留补面。** 因而本轮支持的是 1 cm 精细 TSDF 相对 3 cm 粗 TSDF 的有限改善，未证明补面增加收益，也未证明质量控制器优于始终直接使用精细 TSDF。控制器在这些场景尝试后拒绝补面，还会增加计算成本。该结果不能包装成自适应选帧或新颖基础算法的成功。']
    else:
        counts={stage:sum(r['method']=='controlled' and r['selected_stage']==stage for r in rows) for stage in sorted(stages)}
        lines += ['', '采用阶段计数：'+ '；'.join(f'`{k}` {v} 组' for k,v in counts.items())+'。回退表示没有改善，且候选模型已经消耗计算。本轮比较的是整体控制流程与粗 TSDF，不能单靠这些结果证明控制器优于固定精细 TSDF，也不能归因于自适应选帧。']
    lines += ['',
              '### 主位置误差与代理几何指标', '',
              '|序列|预算|原/新覆盖率|原/新 MAE mm|原/新含缺失截断 MAE mm|共同覆盖原/新 MAE mm|原/新代理 F@5cm|',
              '|---|---|---|---|---|---|---|']
    for d in paired:
        a, b = [lookup[d['scene'], d['budget'], 0, method] for method in ['baseline', 'controlled']]
        lines.append(f'|{d["scene"]}|{d["budget"]:.0%}|{a["holdout_coverage"]:.2%} / {b["holdout_coverage"]:.2%}|{1000*a["holdout_mae_m"]:.2f} / {1000*b["holdout_mae_m"]:.2f}|{1000*a["clipped_mae_with_missing_m"]:.2f} / {1000*b["clipped_mae_with_missing_m"]:.2f}|{1000*d["common_mae_baseline_m"]:.2f} / {1000*d["common_mae_completed_m"]:.2f}|{a["fscore_5cm"]:.4f} / {b["fscore_5cm"]:.4f}|')
    lines += ['', '普通 MAE 只统计已有预测的像素；共同覆盖 MAE 用于检查原有表面是否改善。含缺失的截断 MAE 对所有有效实测像素计分，但会隐藏超过 10 cm 的长尾错误。F-score 以全 300 输入的粗 TSDF 点云作代理参考，每个输出网格确定性采样 15 万点；并非独立真实几何，也不能与早期直接提取 TSDF 点云的 F-score 跨表比较。', '',
              '### 全输入成本参照', '', '|序列|全 300 帧原 TSDF 通过率|重建耗时 s|', '|---|---:|---:|']
    for r in references:
        lines.append(f'|{r["scene"]}|{r["holdout_within_5cm"]:.2%}|{r["total_seconds"]:.2f}|')
    lines += ['', '控制器耗时包括重复构建候选和内部输入检查，不包括外部评估或模型导出；所有候选串行运行，使用 6 个 CPU 线程。单次运行耗时只作成本量级参照，不是重复测量中位数。固定融合帧数不等于固定总读帧数或相同计算预算；不能据此声称端到端加速。', '',
              f'整套评估进程峰值工作集约 {completed["process_peak_working_set_mb"]/1024:.2f} GiB，包括参考模型和外部指标计算，不是单方法内存基准。全过程核验源文件和参数哈希未变。', '',
              '### 复现与产物', '', '```powershell', '$env:OMP_NUM_THREADS="6"', '$env:OPENBLAS_NUM_THREADS="1"', '$env:MKL_NUM_THREADS="1"',
              f'python prepare_three_cases.py --protocol {next(k for k in protocol["source_sha256"] if k.endswith("_protocol.json"))}',
              f'python run_three_cases.py --protocol {next(k for k in protocol["source_sha256"] if k.endswith("_protocol.json"))} --output {ROOT.as_posix()}',
              f'python summarize_three_cases.py --output {ROOT.as_posix()} --archive {args.archive.as_posix()} --section {args.section} --title "{args.title}"', '```', '',
              f'完整文本归档：`{args.archive.as_posix()}`；主采样位置网格：`{ROOT.as_posix()}/<scene>/budget_<15或30>/phase_0/<baseline或controlled>/mesh.ply`。原始数据、网格和中间输出由 Git ignore 排除。本轮没有生成视频，也没有修改 PPT。', '',
              '数据来源：[TUM 数据集](https://webshare.cvg.cit.tum.de/g/rgbd/dataset/)、[相机参数与文件格式](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/file_formats)。', '',
              f'<!-- {args.section}_END -->']
    if args.section=='OBJECT_CASE_VALIDATION':
        lines.insert(4,'**选择偏向：** 用户要求挑选可能表现更好的场景，本轮按官方描述主动选择了物体环绕序列。这是针对性适用场景验证，不能当作随机抽取数据的泛化结论；两组 teddy 的题材相近。\n')
    path = Path('EXPERIMENTS.md')
    text = path.read_text(encoding='utf-8')
    start, end = f'<!-- {args.section}_START -->', f'<!-- {args.section}_END -->'
    section = '\n'.join(lines)
    if start in text:
        before, rest = text.split(start, 1)
        _, after = rest.split(end, 1)
        text = before + section + after
    else:
        text = text.rstrip() + '\n\n' + section + '\n'
    path.write_text(text, encoding='utf-8')
    print(f'Archived all 18 comparisons: {positive} positive, {negative} negative, {fallback} fallbacks; no videos.')


if __name__ == '__main__':
    main()
