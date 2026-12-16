"""Audit every saved request, then summarize complete paired layouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from scripts.association_study import PLAN, ROOT, FLOW, PEAKS, hashes, select, write


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_trace(path, row, config):
    settings = read(path / 'config.json')
    key = row['seed'], row['speed'], row['method']
    cfg = settings['settings']
    if (settings['protocol'] != config['protocol'] or settings['execution'] != 'deterministic'
            or key != (cfg['seed'], cfg['ue_speed'], settings['method'])
            or settings['physical']['csi_precoder'] != 'stale'
            or not settings['physical']['initial_singleton_jt']
            or row['windows'] != config['windows'] or row['affinity'] != config['affinity']
            or row != read(path / 'run.json')):
        raise ValueError(f'Run metadata mismatch at {key}')
    with np.load(path / 'trace.npz', allow_pickle=False) as t:
        g, x, groups = t['gain'], t['requested'], t['groups']
        rates, active, served = t['rate_mbps'], t['active'], t['served_fraction']
        flows, stamps = t['flow_mbps'], t['report_times']
    if (x.dtype != bool or x.shape != (row['windows'], cfg['num_agents'], cfg['num_aps'])
            or not x.any(axis=2).all() or g.shape != x.shape or rates.shape != x.shape[:2]
            or served.shape != x.shape or active.shape != rates.shape
            or any(not np.isfinite(a).all() or a.min() < -1e-8
                   for a in (g, rates, active, served, flows, stamps))
            or np.any(stamps[:, 0] > stamps[:, 1])
            or np.any(stamps[:, 1] > np.arange(len(x))*cfg['slot_dt']*config['steps_per_window'] + 1e-12)
            or np.any(served > active[:, :, None]+1e-9)
            or np.any(active > 1+1e-9) or np.any(served.sum(axis=1) > cfg['max_ap_streams']+1e-9)
            or np.any((active == 0) & (rates > 0))):
        raise ValueError(f'Invalid telemetry at {key}')
    repaired = 0
    for t in range(len(x)):
        expected, count = select(row['method'], g[t], groups, cfg['pilot_symbols'],
                                 g[t-1] if t else None, x[t-1] if t else None)
        if not np.array_equal(expected, x[t]):
            raise ValueError(f'Unexpected request at {key}, window {t}')
        repaired += count
    if repaired != row['repairs']:
        raise ValueError(f'Inconsistent coverage repairs at {key}')
    rank = np.argsort(np.argsort(-g, axis=2, kind='stable'), axis=2)
    nonprefix = ((rank >= x.sum(axis=2, keepdims=True)) & x).any(axis=2)
    metrics = [rates.mean(axis=0).sum(), np.percentile(rates.mean(axis=0), 5),
               x.sum(axis=2).mean(), (x[1:] != x[:-1]).any(axis=2).mean(),
               active.mean(), nonprefix.mean()]
    np.testing.assert_allclose(metrics, [row[k] for k in
        ('mbps', 'p05', 'aps_per_ue', 'switch', 'active', 'nonprefix')], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(flows.mean(axis=0), [row['flow_mbps'][k] for k in FLOW])
    return x.sum(axis=2)


def paired(diff, indices):
    """Equal-weight the three speeds inside a layout before resampling layouts."""
    if diff.ndim != 2 or not np.isfinite(diff).all():
        raise ValueError('Expected finite differences by layout and speed')
    layout = diff.mean(axis=1)
    lo, hi = np.percentile(layout[indices].mean(axis=1), [2.5, 97.5])
    return dict(delta=float(layout.mean()), ci95=[float(lo), float(hi)],
                wins=int((layout > 0).sum()), by_speed=diff.mean(axis=0).tolist())


def markdown(result):
    names = sorted(result['methods'], key=lambda n: -result['methods'][n]['mbps'])
    speeds = ' | '.join(f'{s} m/s' for s in result['speeds'])
    lines = [
        '# 统一相干 JT 的 AP–UE 关联基线',
        '',
        f"确定性开发实验共 {result['runs']} 条 10 秒轨迹，{len(result['layouts'])} 个独立布局。"
        '按速度和布局等权平均。每条轨迹使用 100 个决策窗口，控制器从 30 个 AP 中选站。',
        '方法出处、参数差异及复现命令见[实验协议](../../ASSOCIATION.md)。',
        '',
        '## 用户实际收到的唯一数据速率',
        '',
        f'| 方法 | {speeds} | 均值 | P05 | AP 数/用户 | 非最强前缀 | 切换 | 活跃 |',
        '|---|' + '---:|' * (len(result['speeds']) + 6),
    ]
    for n in names:
        m = result['methods'][n]
        speed = ' | '.join(f'{v:.2f}' for v in m['by_speed'])
        lines.append(f"| {n} | {speed} | {m['mbps']:.2f} | {m['p05']:.2f} | "
                     f"{m['aps_per_ue']:.3f} | {m['nonprefix']:.2%} | {m['switch']:.2%} | {m['active']:.2%} |")
    lines += [
        '', '速率单位为 Mbps。P05 为每条轨迹的用户时间平均速率第 5 百分位再取平均。'
        '非最强前缀指存在一个未选站强于已选站的用户决策占比，平局按索引排序。'
        '切换按集合变化计，活跃按用户实际参与发射的物理块计。',
        '', '## 配对差异', '',
        '| 前者减后者 | 均差 Mbps | 逐项 95% 区间 | 前者领先的布局数 |',
        '|---|---:|---:|---:|']
    for label, d in result['paired'].items():
        lo, hi = d['ci95']
        lines.append(f"| {label} | {d['delta']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                     f"{d['wins']}/{len(result['layouts'])} |")
    lines += [
        '', '在布局内先取三速均差，再按独立布局重采样 20,000 次，区间未作多重比较校正。'
        '本轮只建立基线，不能替代独立测试。',
        f"HybridUA 与同大小对照中大小不匹配的用户决策共 {result['unmatched_hybrid_sizes']} 个。",
        '', '## 前传开销与资源核对', '',
        '| 方法 | 下行数据 | 下行控制 | 其中下行 CSI | 上行控制 | 交付副本/唯一交付 | 空行修复数 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for n in names:
        m = result['methods'][n]
        f = [m['flow_mbps'][k] for k in FLOW]
        lines.append(f"| {n} | {f[0]:.2f} | {f[1]:.2f} | {f[3]:.2f} | {f[2]:.2f} | "
                     f"{f[5]/m['mbps']:.3f} | {m['repairs']} |")
    p = result['peaks']
    lines += ['', '链路流量为全网合计 Mbps。交付副本按实际交付比特计权，'
              '其中不含已预取但尚未交付或被丢弃的数据。下行 CSI 已包含在下行控制中。',
              f"逐步最大功率 {p['power_w']:.8f} W，并发流数 {p['streams']:.0f}，"
              f"下行利用率 {p['dl_ratio']:.6f}，上行利用率 {p['ul_ratio']:.6f}，"
              f"最大记账误差 {p['bit_error']:.3g} bit。所有记录通过容差检查。", '']
    return '\n'.join(lines)


def summarize(out):
    config = read(out / 'config.json')
    if (config['smoke'] or any(config[k] != v for k, v in PLAN.items())
            or config['execution'] != 'deterministic' or config['flow'] != list(FLOW)
            or read(out / 'source_sha256.json') != hashes()):
        raise ValueError('Expected matching development sources and protocol')
    seeds, speeds, names = config['layouts'], config['speeds'], config['methods']
    expected = {(s, v, n) for s in seeds for v in speeds for n in names}
    rows = read(out / 'runs.json')
    table = {(r['seed'], r['speed'], r['method']): r for r in rows}
    if len(rows) != len(expected) or set(table) != expected:
        raise ValueError('Missing or duplicate trajectories')
    unmatched = 0
    for s in seeds:
        for v in speeds:
            if len({table[s, v, n]['scenario'] for n in names}) != 1:
                raise ValueError(f'Unpaired scenarios at {s}/{v}')
            counts = {n: check_trace(out / str(s) / str(v) / n, table[s, v, n], config)
                      for n in names}
            unmatched += int(np.count_nonzero(counts['hybrid'] != counts['hybrid-size']))
    peaks = {p: max(r['peaks'][p] for r in rows) for p in PEAKS}
    if not np.all(np.array(list(peaks.values())) <= [0.200001, 4, 1.000001, 1.000001, .001]):
        raise ValueError(f'Physical budget exceeded: {peaks}')
    methods, rates = {}, {}
    for n in names:
        arm = [table[s, v, n] for s in seeds for v in speeds]
        rates[n] = np.array([r['mbps'] for r in arm]).reshape(len(seeds), len(speeds))
        means = {key: float(np.mean([r[key] for r in arm])) for key in
                 ('mbps', 'p05', 'aps_per_ue', 'active', 'switch', 'nonprefix')}
        flows = {key: float(np.mean([r['flow_mbps'][key] for r in arm])) for key in FLOW}
        methods[n] = dict(means, by_speed=rates[n].mean(axis=0).tolist(), flow_mbps=flows,
                          repairs=sum(r['repairs'] for r in arm))
    indices = np.random.default_rng(640225).integers(len(seeds), size=(20000, len(seeds)))
    diffs = {f'{n} vs {other}': paired(rates[n] - rates[other], indices) for n, other in (
        ('hybrid', 'hybrid-size'), ('fairdiff-hybrid', 'hybrid'), ('fairdiff-top2', 'top2'),
        ('restricted2', 'top2'), ('restricted2', 'top1'), ('top2', 'top1'), ('capa80', 'capa97'))}
    result = dict(protocol=config['protocol'], runs=len(rows), speeds=speeds, layouts=seeds,
                  bootstrap=dict(draws=len(indices), seed=640225, unit='layout', interval='pointwise'),
                  peaks=peaks, unmatched_hybrid_sizes=unmatched, methods=methods, paired=diffs)
    write(out / 'summary.json', result)
    (out / 'RESULTS_ZH.md').write_text(markdown(result), encoding='utf8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'analysis_outputs' / PLAN['protocol'])
    result = summarize(parser.parse_args().output)
    print(result['runs'], 'trajectories verified. Maximum resource use', result['peaks'])
    for name, row in sorted(result['methods'].items(), key=lambda item: -item[1]['mbps']):
        print(f"{name:17s} {row['mbps']:7.2f} Mbps  {row['aps_per_ue']:.2f} APs/UE")
