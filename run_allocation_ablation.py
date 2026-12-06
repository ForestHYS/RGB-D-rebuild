"""Fixed 30-frame allocation sweep; identical endpoint-inclusive sampling in both halves."""
import argparse
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import open3d as o3d
from rgbd_keyframes.dataset import load_tum_sequence, inspect_sequence
from rgbd_keyframes.reconstruction import reconstruct_tsdf, save_reconstruction
from rgbd_keyframes.evaluation import compare_point_clouds, metrics_dict
from run_tum_experiments import holdout_depth_metrics, write_json

ALLOCATIONS = [(3, 27), (6, 24), (9, 21), (12, 18), (15, 15)]


def uniform_in_half(candidates, count):
    if not 2 <= count <= len(candidates):
        raise ValueError('Budget must fit the half and include its endpoints')
    local = np.rint(np.linspace(0, len(candidates)-1, count)).astype(int)
    chosen = [int(candidates[i]) for i in local]
    assert len(chosen) == len(set(chosen)) == count
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/tum/freiburg2_pioneer_slam3_slow_fast_320'))
    p.add_argument('--previous', type=Path, default=Path('output/motion_validation'))
    p.add_argument('--output', type=Path, default=Path('output/allocation_ablation'))
    args = p.parse_args()
    frames = load_tum_sequence(args.data)
    heldout = load_tum_sequence(args.data, suffix='_holdout')
    intr = inspect_sequence(args.data, frames)
    preparation = json.loads((args.data/'preparation.json').read_text(encoding='utf-8'))
    previous = json.loads((args.previous/'protocol.json').read_text(encoding='utf-8'))
    assert previous['preparation'] == preparation and previous['intrinsics'] == asdict(intr)
    split = preparation['split_timestamp']
    halves = [[i for i, f in enumerate(frames) if (f.timestamp < split) == early] for early in [True, False]]
    holdout_halves = [[f for f in heldout if (f.timestamp < split) == early] for early in [True, False]]
    assert len(frames) == 200 and len(heldout) == 40
    assert not ({f.depth_path for f in frames} & {f.depth_path for f in heldout})
    assert len({f.depth_path for f in frames + heldout}) == 240
    params = previous['reconstruction']
    write_json(args.output/'protocol.json', dict(
        data=str(args.data), preparation=preparation, intrinsics=asdict(intr), reconstruction=params,
        allocations=ALLOCATIONS, total_budget=30, candidate_half_counts=list(map(len, halves)),
        holdout_half_counts=list(map(len, holdout_halves)),
        within_half_rule='Round linspace(0, n-1, k), identical rule in both halves; include endpoints of EACH half; fuse in chronological order.',
        control='Only early/late frame counts vary in the five-run sweep. Same inputs, heldout observations, poses, intrinsics and TSDF.',
        scope='Diagnostic development ablation on the previously evaluated clip and heldout set. Best observed ratio is not an independently validated policy.',
        reference='Saved all-200-input TSDF point cloud, geometry proxy not independent ground truth.',
        baselines='Previous global uniform 16/14 and original adaptive 3/27, re-evaluated from saved meshes; outside the controlled sweep. Global uniform does not enforce half endpoints.'))
    reference = o3d.io.read_point_cloud(str(args.previous/'all/point_cloud.ply'))
    assert len(reference.points) > 0

    def evaluate(mesh, cloud):
        row = {**holdout_depth_metrics(mesh, heldout, intr), **metrics_dict(compare_point_clouds(cloud, reference))}
        for name, fs in zip(['early', 'late'], holdout_halves):
            row[name] = holdout_depth_metrics(mesh, fs, intr)
        weighted = sum(row[name]['holdout_within_5cm']*row[name]['holdout_valid_pixels'] for name in ['early', 'late'])/row['holdout_valid_pixels']
        assert abs(weighted-row['holdout_within_5cm']) < 1e-12
        return row

    baselines = []
    for name in ['uniform', 'adaptive']:
        folder = args.previous/'budget_15'/name
        mesh = o3d.io.read_triangle_mesh(str(folder/'mesh.ply'))
        cloud = o3d.io.read_point_cloud(str(folder/'point_cloud.ply'))
        old = json.loads((folder/'metrics.json').read_text())
        measured = evaluate(mesh, cloud)
        for key in ['holdout_within_5cm', 'holdout_coverage', 'holdout_mae_m', 'fscore_5cm']:
            assert abs(measured[key]-old[key]) < 1e-7, (name, key)
        baselines.append(dict(method=name, early_selected=old['early_selected'], late_selected=old['late_selected'], **measured))
    write_json(args.output/'baselines.json', baselines)
    rows = []
    for early, late in ALLOCATIONS:
        indices = sorted(uniform_in_half(halves[0], early)+uniform_in_half(halves[1], late))
        assert len(indices) == len(set(indices)) == 30
        assert sum(frames[i].timestamp < split for i in indices) == early
        folder = args.output/f'early_{early:02d}_late_{late:02d}'
        write_json(folder/'selection.json', dict(indices=indices, timestamps=[frames[i].timestamp for i in indices], early_selected=early, late_selected=late))
        result = reconstruct_tsdf(frames, indices, intr, **params)
        save_reconstruction(result, folder)
        row = dict(early_selected=early, late_selected=late, selected_frames=len(indices), **evaluate(result.mesh, result.point_cloud))
        rows.append(row)
        write_json(folder/'metrics.json', row)
        write_json(args.output/'summary.json', rows)
        print(f'{early}/{late}: all={row["holdout_within_5cm"]:.6f}, early={row["early"]["holdout_within_5cm"]:.6f}, late={row["late"]["holdout_within_5cm"]:.6f}, MAE={1000*row["holdout_mae_m"]:.3f}mm, F5={row["fscore_5cm"]:.6f}', flush=True)
    plot(args.output, rows, baselines, frames, preparation)
    report(args.output, rows, baselines)
    print('Allocation ablation complete', flush=True)


def plot(out, rows, baselines, frames, preparation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False
    x = np.arange(len(rows)); labels = [f'{r["early_selected"]}/{r["late_selected"]}' for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), layout='constrained')
    ax = axes[0]
    for region, label, color in [(None, '全段', '#770F80'), ('early', '前半段', '#4C78A8'), ('late', '后半段', '#E58B35')]:
        values = [100*(r if region is None else r[region])['holdout_within_5cm'] for r in rows]
        ax.plot(x, values, 'o-', label=label, color=color)
        for xx, yy in zip(x, values):ax.annotate(f'{yy:.2f}', (xx, yy), xytext=(0, 6), textcoords='offset points', ha='center', fontsize=9)
    for b, label, color in zip(baselines, ['原全局均匀：全段', '原自适应：全段'], ['#444444', '#999999']):
        ax.axhline(100*b['holdout_within_5cm'], ls='--', color=color, lw=1, label=label)
    ax.set_ylim(75, 96);ax.set_ylabel('留出深度 5 cm 内通过率 (%)');ax.set_xlabel('前半段 / 后半段帧数（总数 30）')
    ax.set_xticks(x, labels);ax.set_title('只改变预算分配，段内均使用等距选帧');ax.legend(fontsize=9, ncol=2, loc='upper left');ax.grid(alpha=.2)
    ax = axes[1]
    t = np.array([f.timestamp-preparation['start_timestamp'] for f in frames])
    for j, r in enumerate(rows):
        path=out/f'early_{r["early_selected"]:02d}_late_{r["late_selected"]:02d}'/'selection.json'
        indices=json.loads(path.read_text())['indices']
        ax.scatter(t[indices], [j]*len(indices), marker='|', s=100, color='#770F80')
    ax.axvline(5, color='#444444', ls='--');ax.axvspan(0, 5, alpha=.08, color='#4C78A8')
    ax.set_yticks(x, labels);ax.invert_yaxis();ax.set_xlim(0, 10);ax.set_xlabel('片段内时间 (s)');ax.set_title('五种分配对应的实际选帧位置');ax.grid(alpha=.15)
    fig.savefig(out/'allocation_comparison.png', dpi=170);plt.close(fig)


def report(out, rows, baselines):
    baseline = baselines[0];old = baselines[1]
    best = max(rows, key=lambda r:r['holdout_within_5cm'])
    lines=['# 固定 30 帧的前后预算分配消融（2026-12-07）', '',
        '沿用 TUM freiburg2_pioneer_slam3 的同一 10 秒片段、200 候选输入帧和 40 留出帧（前 21、后 19）。在原来的第 5 秒分割，前后分别有 104、96 个候选帧。TSDF、位姿与内参均保持不变。', '',
        '段内规则统一为按候选帧序号等距选取 round(linspace(0,n−1,k))，每段均包含自己的首尾帧；总数严格为 30，按时间顺序融合。没有按质量分数、运动分数或评价结果挑选段内帧。五个比例在运行前固定。', '',
        '|前/后帧数|全段留出通过率|前段通过率|后段通过率|全段覆盖率|MAE mm|代理 F@5cm|相对原全局均匀 pp|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f'|{r["early_selected"]}/{r["late_selected"]}|{r["holdout_within_5cm"]:.2%}|{r["early"]["holdout_within_5cm"]:.2%}|{r["late"]["holdout_within_5cm"]:.2%}|{r["holdout_coverage"]:.2%}|{1000*r["holdout_mae_m"]:.2f}|{r["fscore_5cm"]:.4f}|{100*(r["holdout_within_5cm"]-baseline["holdout_within_5cm"]):+.2f}|')
    lines += ['', '全段通过率以全部有效留出像素为分母，缺失预测记不通过，并非前后两段通过率的简单平均。MAE 仅统计有预测的像素。F-score 参考为 200 输入帧融合点云，是代理参考而非独立几何真值。', '',
        '## 原方法参照（不属于五组分配消融）', '',
        '|方法|前/后帧数|全段通过率|前段通过率|后段通过率|', '|---|---:|---:|---:|---:|']
    for b,label in zip(baselines,['原全局均匀','原自适应']):
        lines.append(f'|{label}|{b["early_selected"]}/{b["late_selected"]}|{b["holdout_within_5cm"]:.2%}|{b["early"]["holdout_within_5cm"]:.2%}|{b["late"]["holdout_within_5cm"]:.2%}|')
    lines += ['', '两个参照从已保存模型重新评价，与上次的指标在 1e-7 内一致。原全局均匀是对整个序列等距采样，前后实际为 16/14，不强制包含两段边界；因此 15/15 分段均匀与原全局均匀并非同一组帧，不能把差异单独归因于分配比例。', '',
        '## 诊断', '',
        f'- 五组中观察到的最佳全段通过率为 {best["early_selected"]}/{best["late_selected"]}：{best["holdout_within_5cm"]:.2%}；相对原全局均匀 {100*(best["holdout_within_5cm"]-baseline["holdout_within_5cm"]):+.2f} 个百分点。',
        f'- 同为 3/27 时，段内均匀相对原自适应：全段 {100*(rows[0]["holdout_within_5cm"]-old["holdout_within_5cm"]):+.2f}、前段 {100*(rows[0]["early"]["holdout_within_5cm"]-old["early"]["holdout_within_5cm"]):+.2f}、后段 {100*(rows[0]["late"]["holdout_within_5cm"]-old["late"]["holdout_within_5cm"]):+.2f} 个百分点。这一对照保持前后数量相同，改变了具体选中帧和段内覆盖。',
        f'- 在相同段内规则下，从 3/27 改为 15/15，全段通过率变化为 {100*(rows[-1]["holdout_within_5cm"]-rows[0]["holdout_within_5cm"]):+.2f} 个百分点。', '',
        '这组结果更支持预算过度偏向后半段是一个问题：3/27 换成段内均匀，整体几乎没有改变；分配接近平衡后则有所改善。但 12/18 比 9/21 更差，曲线不是单调关系，具体采样位置也影响结果。尚不能把全部退化单独归因于分配比例或重复融合次数，也不能由一次最优点证明均分是通用最优策略。', '',
        '本次复用了已分析的片段及留出集，属于诊断性开发实验。五个确定性采样结果不是统计重复；最佳比例不可直接当作泛化规律，也没有证明某一分配在所有段内选帧规则下最优。分配改变时具体帧位置也随固定规则变化；要进一步分离采样相位与观测次数的影响，需要额外设计消融。', '',
        '复现：设 OMP_NUM_THREADS=6、OPENBLAS_NUM_THREADS=1、MKL_NUM_THREADS=1，然后运行 `python run_allocation_ablation.py`。所有选帧索引、模型、指标、协议与图保存在 `output/allocation_ablation/`。', '']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
