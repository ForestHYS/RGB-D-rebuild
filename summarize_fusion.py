"""Persist all fusion attempts and the frozen audit in versioned text reports."""
import json
from pathlib import Path
from run_tum_experiments import write_json


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def main():
    development=[read('output/fusion_development/room/summary.json'),read('output/fusion_round2/room/summary.json')]
    audit=read('output/fusion_audit/summary.json')
    comparisons={f'{scene}_{round(100*b)}':read(f'output/fusion_audit/{scene}/budget_{round(100*b)}/comparisons.json') for scene in ['room','desk'] for b in [.15,.30]}
    write_json(Path('experiments/fusion_results.json'),dict(
        snapshot_commit='f023ea3',development_rounds=development,audit=audit,comparisons=comparisons,
        development_protocols=[read('output/fusion_development/room/protocol.json'),read('output/fusion_round2/room/protocol.json')],
        audit_protocol=read('output/fusion_audit/protocol.json'),
        audit_manifests={scene:read(f'data/tum/rgbd_dataset_freiburg1_{scene}_320/audit_preparation.json') for scene in ['room','desk']},
        audit_per_view={f'{scene}_{round(100*b)}_{method}':read(f'output/fusion_audit/{scene}/budget_{round(100*b)}/{method}/per_view.json')
                        for scene in ['room','desk'] for b in [.15,.30] for method in ['uniform','fusion']}))
    lines=['<!-- FUSION_AUDIT_START -->','## 均匀初始化与深度一致性覆盖融合（2026-12-07）','',
        '改动前快照：`f023ea3`。本阶段选帧融合未达到跨场景稳定改善的要求，未纳入主程序；仅保留实验代码与失败记录。后续已扩展到重建后端，见本文后续验证章节。未修改 proposal 或 PPT。','',
        '### 方法与动机','',
        '原三维覆盖用离散世界体素作为目标，但占据更多体素不一定意味着能解释更多实际深度观测。本次融合保留均匀抽帧的时间覆盖，将几何收益改为输入视角中的深度一致性覆盖，并保留深度质量约束。','',
        '1. 从均匀抽帧的 K 个锚点初始化，每个时间分区最终保留一帧，首尾固定。',
        '2. 对全部 300 个输入深度图每隔 16 像素取样，利用已知位姿建立世界点；这些目标全部来自输入，不读取留出深度。',
        '3. 将目标点重投影到每个候选帧。出视野、遮挡或深度差 ≥5 cm 时支持为 0；其余支持为 `q=max(0,1-|z_observed-z_projected|/0.05)`。',
        '4. 最大化 `F(S)=Σ_p [1-exp(-Σ_(i∈S) q_ip/0.5)]`，鼓励解释尚未覆盖的观测，同时使重复观测收益迅速递减。',
        '5. 最多三轮局部交换，计算完整的 `F(S-old+new)-F(S)`，只接受正增益；替换帧的有效深度率和局部可靠深度率均不得比原均匀锚点低超过 3 个百分点。','',
        '该组合是项目中的方法扩展；重投影、收益递减覆盖和局部搜索本身属于已有通用思想，不声称首次提出。优化的是输入观测代理目标，不能保证真实重建质量单调提高。原运动自适应未作为融合主项。','',
        '### 开发过程：完整保留两轮尝试','',
        'room 原有 40 个留出观测已经被反复查看，本节明确视为开发集。第一轮 8 个变体，第二轮依据第一轮结果追加 4 个变体；两档预算均测试。最终根据 15% 档通过率、MAE 和代理 F-score 的联合表现选定 `ray_tau05`。这是调参后的开发结果，不是盲测。','',
        '|轮次|方法|15%通过率|相对均匀 pp|30%通过率|相对均匀 pp|',
        '|---|---|---:|---:|---:|---:|']
    for round_id,rows in enumerate(development,1):
        methods=list(dict.fromkeys(r['method'] for r in rows))
        for method in methods:
            subset=[next(r for r in rows if r['method']==method and r['budget']==b) for b in [.15,.30]]
            base=[next(r for r in rows if r['method']=='uniform' and r['budget']==b) for b in [.15,.30]]
            values=[x['holdout_within_5cm'] for x in subset]
            delta=[100*(x['holdout_within_5cm']-u['holdout_within_5cm']) for x,u in zip(subset,base)]
            lines.append(f'|{round_id}|{method}|{values[0]:.2%}|{delta[0]:+.2f}|{values[1]:.2%}|{delta[1]:+.2f}|')
    lines+=['','细化覆盖体素、放宽换帧范围和提高重复观测奖励均未带来稳定优势。最终参数在 `experiments/fusion_frozen.json` 中固定，并在新增观测评价前保存。','',
        '### 冻结后复核：每个场景新增 120 个深度观测','',
        '从已经下载的 TUM 原始包中，剔除 300 输入帧与 40 开发观测所用的所有深度文件，再按全轨迹均匀抽取 120 个不同深度文件。room 和 desk 均验证零深度文件交集。保留 320×240 分辨率、真值位姿、TSDF 体素 3 cm/截断 9 cm/深度上限 4 m。所有方法严格选 45 或 90 帧。新增观测只用于冻结后的评价。','',
        '这些观测来自相同轨迹、与输入相邻并有时间相关性，不能称为独立场景或独立几何真值。desk 用同一参数作场景迁移检查，未针对 desk 调参。','',
        '|场景|预算|方法|新增观测5cm通过率|覆盖率|MAE mm|含缺失截断MAE mm|代理F@5cm|',
        '|---|---|---|---:|---:|---:|---:|---:|']
    for r in audit:
        lines.append(f'|{r["scene"]}|{r["budget"]:.0%}|{r["method"]}|{r["holdout_within_5cm"]:.2%}|{r["holdout_coverage"]:.2%}|{1000*r["holdout_mae_m"]:.2f}|{1000*r["clipped_mae_with_missing_m"]:.2f}|{r["fscore_5cm"]:.4f}|')
    lines+=['','通过率以全部有效实测深度像素为分母，缺失预测算失败；MAE 只统计有预测的像素。补充的截断 MAE 将误差截断至 10 cm，缺失也记 10 cm，以避免单看已覆盖像素误差。F-score 的参考仍是全 300 输入帧融合代理模型。','',
        '均匀偏移基线把内部采样位置移动 ±1/4 个均匀间隔，保留首尾和同一帧数；用于检查某一均匀相位恰好较差的影响。','',
        '|场景|预算|新融合相对均匀 pp|时间块bootstrap 95%区间 pp|改善/变差视角数|',
        '|---|---|---:|---|---|']
    for key,comp in comparisons.items():
        scene,b=key.split('_');c=comp['fusion'];lo,hi=c['temporal_block_bootstrap_95_pp']
        lines.append(f'|{scene}|{b}%|{c["delta_pp"]:+.2f}|[{lo:+.2f}, {hi:+.2f}]|{c["improved_views"]}/{c["worse_views"]}|')
    lines+=['','置信区间将 120 个相邻观测划为 12 个连续时间块，成对重采样 4000 次；仅描述该轨迹中的差异，不证明跨场景显著性。未把数十万个像素当成独立样本。','',
        '### 耗时与适用边界','',
        '|场景|预算|方法|选帧 s|重建 s|合计 s|',
        '|---|---|---|---:|---:|---:|']
    for r in audit:
        if 'total_seconds_median' in r:
            lines.append(f'|{r["scene"]}|{r["budget"]:.0%}|{r["method"]}|{r["selection_seconds_median"]:.3f}|{r["reconstruction_seconds_median"]:.3f}|{r["total_seconds_median"]:.3f}|')
    lines+=['','CPU 运行，预热一轮后交替顺序复测三轮，表中为中位数。每次重新读取图像、计算特征与选择，包含 TSDF 融合和模型提取，不含评价和文件导出；没有用开发缓存冒充在线选帧耗时。','',
        '**结论：有效结果集中在 room、15% 预算。** 新增观测通过率从 74.49% 提至 77.04%（+2.55 个百分点），MAE 从 54.96 降至 51.93 mm，代理 F 从 0.8288 提至 0.8538；优于两个偏移均匀基线和原三维覆盖。开发集 +3.00 pp、新增观测 +2.55 pp 方向一致，但幅度有限，不应描述成视觉质量大幅提升。','',
        '**失败与代价：** room 30% 的 +0.23 pp 和 desk 15% 的 +0.01 pp 均不足以认定有效；desk 30% 反而下降 1.09 pp。选帧开销较高，room 15% 合计约 4.98 s、均匀约 0.86 s，因此没有端到端速度优势。它是离线固定融合帧数下的质量选项，不是默认替代均匀抽帧的通用方案。','',
        '### 复现与演示','',
        '先运行 `prepare_tum.py --sequences room desk --frames 300 --holdout 40` 准备数据，并使用原实验流程生成 `output/tum_experiments/{scene}/all/point_cloud.ply` 参考。设置 `OMP_NUM_THREADS=6`、`OPENBLAS_NUM_THREADS=1`、`MKL_NUM_THREADS=1`，再运行：','',
        '```powershell',
        'python run_fusion_development.py',
        'python run_fusion_development.py --round2 --output output/fusion_round2',
        'python prepare_fusion_audit.py',
        'python run_fusion_audit.py',
        'python make_fusion_visuals.py',
        'python summarize_fusion.py',
        '```','',
        '开发结果、复核结果、选择索引、参数、源文件哈希、新增观测索引和逐视角计数归档在 `experiments/fusion_results.json`，可随 Git 留档。模型和演示在 `output/fusion_audit/`，不进入 Git。','',
        '- `audit_comparison.png`：两场景两预算及全部复核基线。',
        '- `room15_per_view_gain.png`：全部新增视角的改善与退化。',
        '- `room15_error_maps.png`：固定轨迹 10%、50%、90% 位置的误差分类图，未挑选最高收益视角。',
        '- `room15_fusion_comparison.mp4`：10 秒最终模型同步旋转，统一相机、比例和朝向。','',
        '<!-- FUSION_AUDIT_END -->']
    path=Path('EXPERIMENTS.md');text=path.read_text(encoding='utf-8')
    start='<!-- FUSION_AUDIT_START -->';end='<!-- FUSION_AUDIT_END -->'
    section='\n'.join(lines)
    if start in text:
        before,rest=text.split(start,1);_,after=rest.split(end,1);text=before+section+after
    else:text=text.rstrip()+'\n\n'+section+'\n'
    path.write_text(text,encoding='utf-8')
    print('All attempts, audit and report archived',flush=True)

if __name__=='__main__':main()
