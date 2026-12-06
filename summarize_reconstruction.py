"""Archive successful and failed attempts, with the chronology of validation intact."""
import json
from pathlib import Path
from run_tum_experiments import write_json


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    groups=['consistency_development','reconstruction_development','reconstruction_round2',
        'pose_refinement_development','surface_development','surface_round2','surface_visibility']
    development={name:read(f'output/{name}/summary.json') for name in groups}
    fixed=read('output/reconstruction_validation/summary.json')
    controlled=read('output/controller_validation/summary.json')
    replay=read('output/controller_development/summary.json')
    comparisons=read('output/controller_validation/comparisons.json')
    diagnostics=read('output/controller_validation/paired_pixel_diagnostics.json')
    archive=dict(snapshot_commit='f023ea3',development=development,
        development_protocols={name:read(f'output/{name}/protocol.json') for name in groups},
        fixed_pipeline=read('output/reconstruction_validation/protocol.json'),fixed_validation=fixed,
        fixed_comparisons=read('output/reconstruction_validation/comparisons.json'),
        controller_development=replay,controller_validation=controlled,controller_comparisons=comparisons,
        controller_protocol=read('output/controller_validation/protocol.json'),paired_pixels=diagnostics,
        process_memory=read('output/reconstruction_validation/process_memory.json'),
        desk2_data=read('data/tum/rgbd_dataset_freiburg1_desk2_320/preparation.json'),
        validation_data={s:read(f'data/tum/rgbd_dataset_freiburg1_{s}_320/validation_preparation.json') for s in ['room','desk']},
        pioneer_data=read('data/tum/rgbd_dataset_freiburg2_pioneer_slam3_full_320/validation_preparation.json'))
    archive['controller_input_checks']={f'{s}_{round(100*b)}_{phase}':read(f'output/controller_validation/{s}/budget_{round(100*b)}/phase_{phase}/input_quality_checks.json')
        for s in ['room','desk','desk2','pioneer_full'] for b in [.15,.30] for phase in ([0,-.25,.25] if s=='desk2' else [0])}
    archive['controller_per_view']={f'{s}_{round(100*b)}_{phase}_{method}':read(f'output/controller_validation/{s}/budget_{round(100*b)}/phase_{phase}/{method}/per_view.json')
        for s in ['room','desk','desk2','pioneer_full'] for b in [.15,.30] for phase in ([0,-.25,.25] if s=='desk2' else [0]) for method in ['baseline','controlled']}
    write_json(Path('experiments/reconstruction_results.json'),archive)
    lines=['<!-- RECONSTRUCTION_CONTROL_START -->','## 重建后端优化与输入质量控制（2026-12-07）','',
        '**本节取代“仅一组融合选帧为正即可收尾”的结论。** 原选帧融合没有表现出稳定优势，保留为实验记录，不纳入 `main.py`。当前有效改进来自重建后端：精细 TSDF、受观测范围限制的表面重建、输入侧质量检查和回退。用户已明确允许非选帧方法。','',
        '### 最终实现','',
        '1. 保持均匀选帧，300 输入中严格融合 45 / 90 个不同帧索引。原 TSDF 为 3 cm 体素、9 cm 截断带。',
        '2. 构建 1 cm 体素、9 cm 截断带的精细 TSDF，得到预融合后的点及法线。体素分辨率和截断带宽分别测试，未将它们机械绑定。',
        '3. 必要时进行深度为 9 的 Poisson 表面重建，scale=1.05；裁剪至输入点包围盒，并移除距预融合点集超过 6 cm 的网格顶点及其关联三角形。这是有限支撑的补面，不保证闭合或正确恢复完全未观测区域。',
        '4. 从未融合的候选输入中按时间均匀取最多 32 个不同深度文件，排除所有已融合深度文件；每 8 像素采样，比较渲染深度与实测深度。损失为平均绝对误差截断至 10 cm，缺失预测也罚 10 cm。',
        '5. 精细 TSDF 的输入检验损失至少改善 0.5 mm 才采用；否则回退原 TSDF。只有精细模型检验覆盖率低于 98% 时才尝试补面，补面再改善至少 0.5 mm 才保留。','',
        '控制器是确定性质量检查流程，不需要模型训练、GPU 或大语言模型 API。控制器不读取外部留出观测，也没有按场景名称指定方法。它使用额外的未融合输入深度进行检查，因此“45/90 帧预算”指几何融合使用的帧数，不是只访问 45/90 张图；最多另外访问 32 个深度观测，且候选阶段会重复融合同一批帧。','',
        '入口：`reconstruct_surface.py`。默认 `--surface-mode controlled`；另提供 `fine_tsdf` 和 `completed` 两个固定模式以复现消融。原主程序及其默认方法保留不变。','',
        '### 验证时间线与防止结果混用','',
        '- 原有 room/desk 各 40 个留出观测，加上第一轮各 120 个观测，均已被查看，后续明确作为开发数据（合计各 160）。',
        '- 固定“精细 TSDF＋受限补面”配置后，另取 room/desk 各 90 个未使用深度观测，并迁移到 pioneer 完整 111.4 秒轨迹。它在 room/desk 三个采样位置均改善，但 pioneer、30%、主采样位置退化 2.59 pp。该失败完整保留。',
        '- 看到 pioneer 失败后才设计质量控制器；所以 room/desk/pioneer 的结果只能称为控制器开发检查，不能再次包装为盲测。',
        '- 控制器参数在下载 `freiburg1_desk2` 图像前冻结。desk2 使用 300 个全轨迹输入和 90 个深度互斥的外部留出观测，测试两档预算和三个采样位置，之后未再调参。desk2 是此前未使用的新录制，但与 desk 属于同一办公区域，不能声称新环境泛化。','',
        '全部使用 320×240 注册 RGB-D、TUM 已知位姿、深度尺度 5000、深度上限 4 m。未引入训练数据。采样位置为原均匀网格及内部点偏移 ±1/4 间隔，首尾及帧数相同。','',
        '### 最终控制器：主采样位置','',
        '|录制|预算|原 TSDF 5cm通过率|控制器通过率|变化 pp|采用阶段|原/控制器耗时 s|评价角色|',
        '|---|---|---:|---:|---:|---|---|---|']
    for scene in ['room','desk','desk2','pioneer_full']:
        for budget in [.15,.30]:
            sub={r['method']:r for r in controlled if r['scene']==scene and r['budget']==budget and r['phase']==0}
            base,new=sub['baseline'],sub['controlled'];delta=100*(new['holdout_within_5cm']-base['holdout_within_5cm'])
            role='冻结后新录制验证' if scene=='desk2' else '开发检查'
            lines.append(f'|{scene}|{budget:.0%}|{base["holdout_within_5cm"]:.2%}|{new["holdout_within_5cm"]:.2%}|{delta:+.2f}|{new["selected_stage"]}|{base["total_seconds"]:.2f} / {new["total_seconds"]:.2f}|{role}|')
    lines+=['','pioneer 30% 主采样位置的回退结果是 **0 提升**，不是正收益；它避免了固定补面的退化。pioneer 15% 主采样位置的成对时间块区间跨过 0，且普通 MAE 和共同覆盖像素 MAE 变差：截断损失可能低估长尾错误，不能认定该配置全面或稳定改善。','',
        '### 冻结后 desk2：全部六组，不挑采样位置','',
        '|预算|采样偏移|采用阶段|通过率改善 pp|成对时间块95%区间 pp|',
        '|---|---:|---|---:|---|']
    for budget in [.15,.30]:
        for phase in [0,-.25,.25]:
            r=next(x for x in controlled if x['scene']=='desk2' and x['budget']==budget and x['phase']==phase and x['method']=='controlled')
            c=comparisons[f'desk2_{round(100*budget)}_{phase}'];lo,hi=c['temporal_block_bootstrap_95_pp']
            lines.append(f'|{budget:.0%}|{phase:+.2f}|{r["selected_stage"]}|{c["delta_pp"]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|')
    lines+=['','区间以连续时间块为单位成对重采样，未把像素当成独立样本；它只描述该录制中的差异，不是跨环境显著性证明。完整逐配置指标、控制器输入分数与选用阶段见 `experiments/reconstruction_results.json`。','',
        '### 覆盖、误差与代理几何指标','',
        '通过率以全部有效实测像素为分母，缺失预测算失败。普通 MAE 只计算已有预测的像素，补出困难区域后可能上升，不能单独用于比较。另报告含缺失的截断 MAE，以及两模型共同覆盖像素上的 MAE。','',
        '|录制|预算|原/新覆盖率|原/新MAE mm|原/新含缺失截断MAE mm|共同覆盖原/新MAE mm|原/新代理F@5cm|',
        '|---|---|---|---|---|---|---|']
    for d in diagnostics:
        sub={r['method']:r for r in controlled if r['scene']==d['scene'] and r['budget']==d['budget'] and r['phase']==0}
        a,b=sub['baseline'],sub['controlled']
        lines.append(f'|{d["scene"]}|{d["budget"]:.0%}|{a["holdout_coverage"]:.2%} / {b["holdout_coverage"]:.2%}|{1000*a["holdout_mae_m"]:.2f} / {1000*b["holdout_mae_m"]:.2f}|{1000*a["clipped_mae_with_missing_m"]:.2f} / {1000*b["clipped_mae_with_missing_m"]:.2f}|{1000*d["common_mae_baseline_m"]:.2f} / {1000*d["common_mae_completed_m"]:.2f}|{d["baseline_proxy"]["fscore_5cm"]:.4f} / {d["controlled_proxy"]["fscore_5cm"]:.4f}|')
    lines+=['','F-score 用每个实际输出网格相同随机种子的 15 万均匀表面采样点计算，参考是全 300 输入的粗 TSDF 点云，仅是代理参考。该采样口径与早期直接用 TSDF 提取点云的 F-score 不同，数值不能跨表直接比较。保留所有下降项，不用 F-score 代替独立观测检验。','',
        '### 消融与失败记录','',
        '下表在已查看的 160 个开发观测上比较，同一行使用相同设置覆盖四种情况。数值是相对原均匀＋3 cm TSDF 的 5 cm 通过率变化。','',
        '|实验组/方法|room15 pp|room30 pp|desk15 pp|desk30 pp|',
        '|---|---:|---:|---:|---:|']
    bases={(r['scene'],r['budget']):r for r in development['reconstruction_development'] if r['method']=='baseline'}
    for group,rows in development.items():
        methods=list(dict.fromkeys(r.get('method',f'icp_{r["strength"]}' if 'strength' in r else 'visibility') for r in rows))
        for method in methods:
            if method in ['baseline','uniform']:continue
            values=[]
            for scene,budget in [('room',.15),('room',.30),('desk',.15),('desk',.30)]:
                r=next(x for x in rows if x['scene']==scene and x['budget']==budget and x.get('method',f'icp_{x["strength"]}' if 'strength' in x else 'visibility')==method)
                values.append(100*(r['holdout_within_5cm']-bases[scene,budget]['holdout_within_5cm']))
            lines.append('|'+group+'/'+method+'|'+'|'.join(f'{v:+.2f}' for v in values)+'|')
    lines+=['','低成本滤波、深度时间位姿、扩大截断带、加粗体素、直接原始点云 Poisson、过强的自由空间裁剪，都未给出足够稳定的改进。输入多视角质量与带符号误差选帧也失败。原始点云直接补面的退化说明，本实现不能跳过 TSDF 预融合后直接套用表面重建。所有尝试及参数均保留，未删除负结果。','',
        '### 成本、研究贡献与边界','',
        '- 固定采样预算下，room/desk 两档均有可复现的正向结果；新录制 desk2 六组也均为正。控制器会跳过收益很小的补面，或在输入检查不通过时保留原模型，但没有数学上的外部质量保证。',
        '- 质量提高伴随更多计算。本次实际控制器运行约 5–33 秒，原粗 TSDF 约 1–2 秒，使用 6 个 CPU 线程；没有端到端加速。即使最终回退，已计算的候选成本仍计入。全 300 帧粗 TSDF 在部分场景更快且质量更好，也必须作为成本参照，不能声称新流程在同等时间预算下胜出。',
        '- 固定管线整套验证进程（包括参考模型及评估）峰值工作集约 4.04 GiB；这不是单方法内存基准。模型构建无需 GPU 或训练，但细网格会增加内存和文件体积。',
        '- TSDF、Poisson、局部搜索及渲染验证都不是新发明。项目贡献应表述为固定融合预算下的后端组合、输入质量检查和失败回退，以及完整的消融/迁移/负结果分析；不能归功于原自适应选帧，也不能包装成新颖基础算法。',
        '- 全部基于已知位姿，未验证 SLAM 位姿估计误差下的稳健性。Poisson 可能产生错误补面，远离输入点的裁剪只能限制外推，不能消除错误。pioneer 的失败与回退已在结果中明确呈现。','',
        '相关依据：[Open3D TSDF integration](https://www.open3d.org/docs/latest/tutorial/pipelines/rgbd_integration.html)、[Open3D surface reconstruction](https://www.open3d.org/docs/latest/tutorial/geometry/surface_reconstruction.html)、[Kazhdan & Hoppe, Screened Poisson Surface Reconstruction (2013)](https://hhoppe.com/screenedpoisson.pdf)。','',
        '### 运行与产物','',
        '```powershell',
        '$env:OMP_NUM_THREADS="6"',
        '$env:OPENBLAS_NUM_THREADS="1"',
        '$env:MKL_NUM_THREADS="1"',
        'python reconstruct_surface.py --data data/tum/rgbd_dataset_freiburg1_room_320 --output output/my_room --budget-ratio .15',
        'python -m pytest -q',
        '```','',
        '新录制数据：`python prepare_tum.py --sequences desk2 --frames 300 --holdout 90`，然后运行 `python run_controller_validation.py`。完整固定管线复现：`prepare_reconstruction_validation.py`、`run_reconstruction_validation.py`。所有数据划分、源文件哈希和失败结果归档在 `experiments/reconstruction_results.json`。',
        '最终演示：`output/controller_validation/controlled_reconstruction_demo.mp4`，原模型与控制器实际输出使用同一相机和旋转角度；回退情况也显示。图表：`controller_comparison.png`。模型与视频由 `.gitignore` 排除，文本结果和源代码进入 Git。','',
        '<!-- RECONSTRUCTION_CONTROL_END -->']
    path=Path('EXPERIMENTS.md');text=path.read_text(encoding='utf-8');section='\n'.join(lines)
    start='<!-- RECONSTRUCTION_CONTROL_START -->';end='<!-- RECONSTRUCTION_CONTROL_END -->'
    if start in text:
        before,rest=text.split(start,1);_,after=rest.split(end,1);text=before+section+after
    else:text=text.rstrip()+'\n\n'+section+'\n'
    path.write_text(text,encoding='utf-8');print('Reconstruction/controller results archived with all failures',flush=True)

if __name__=='__main__':main()
