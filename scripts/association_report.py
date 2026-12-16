"""Audit every saved request, then summarize complete paired layouts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.association_study import PLAN, ROOT, FLOW, PEAKS, hashes, radio_settings, select, write
from scripts.peer_control import settings as panel_settings


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def check_trace(path, row, config, profile='main'):
    settings = read(path / 'config.json')
    key = row['seed'], row['speed'], row['method']
    cfg = settings['settings']
    params = radio_settings(profile)
    period = config['steps_per_window']
    expected = expected_settings(row['seed'], row['speed'], config['windows'] * period, params)
    if (settings['protocol'] != config['protocol'] or settings['execution'] != 'deterministic'
            or settings['profile'] != profile or row['profile'] != profile
            or cfg != expected
            or any(settings['physical'][k] != v for k, v in params.items() if k in settings['physical'])
            or settings['power_w'] != params['power_w'] or settings['bandwidth_hz'] != params['bandwidth_hz']
            or row['seconds'] != config['windows'] * period * params['slot_dt']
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
        ages, grid, lost = t['age_histogram'], t['age_grid_ms'], t['inactive_blocks']
        capacity, queue, busy = t['capacity'], t['queue_ratio'], t['busy_fraction']
    pilot_ms = cfg['pilot_symbols'] * cfg['pilot_symbol_us'] / 1000
    data_ms = cfg['radio_block_ms'] - pilot_ms
    ready_ms = data_ms * (1 - cfg['downlink_data_fraction'])
    blocks = int(round(cfg['slot_dt'] * 1000 / cfg['radio_block_ms'])) * config['steps_per_window']
    if (capacity.shape != (cfg['num_aps'],) or not np.isfinite(capacity).all()
            or np.any(capacity < cfg['backhaul_lo']) or np.any(capacity > cfg['backhaul_hi'])
            or hashlib.sha256(capacity.tobytes()).hexdigest() != row['links']
            or not np.isclose(settings['csi_deadline_ms'], ready_ms)
            or queue.shape != (len(x), cfg['num_aps']) or busy.shape != queue.shape
            or lost.shape != (len(x), 3) or ages.shape != (len(x), len(grid))
            or not all(np.issubdtype(a.dtype, np.integer) for a in (lost, ages))
            or len(grid) != 1 + int(np.ceil(cfg['csi_max_age_ms'] / cfg['radio_block_ms']))
            or ages[:, grid - data_ms * cfg['downlink_data_fraction']/2 > cfg['csi_max_age_ms'] + 1e-9].any()
            or np.any(ages < 0) or np.any(lost < 0) or not ages.sum()
            or np.any(ages.sum(axis=1) + lost.sum(axis=1) != blocks * cfg['num_agents'])
            or any(not np.isfinite(a).all() or np.any(a < -1e-8) or np.any(a > 1+1e-8)
                   for a in (queue, busy))):
        raise ValueError(f'Invalid transport or age trace at {key}')
    np.testing.assert_allclose(grid, (ready_ms+data_ms)/2 + np.arange(len(grid))*cfg['radio_block_ms'])
    np.testing.assert_allclose(ages.sum(axis=1), blocks*active.sum(axis=1), atol=1e-8)
    np.testing.assert_array_equal(lost.sum(axis=0), row['inactive_blocks'])
    np.testing.assert_allclose(
        [np.average(grid, weights=ages.sum(axis=0)), ages[:, 1:].sum()/ages.sum(), queue.mean(), busy.mean()],
        [row[k] for k in ('age_ms', 'older_fraction', 'mean_buffer', 'busy')])
    if (x.dtype != bool or x.shape != (row['windows'], cfg['num_agents'], cfg['num_aps'])
            or not x.any(axis=2).all() or g.shape != x.shape or rates.shape != x.shape[:2]
            or served.shape != x.shape or active.shape != rates.shape
            or flows.shape != (len(x), len(FLOW)) or stamps.shape != (len(x), 2)
            or np.any(flows[:, 3:5] > flows[:, 1:3] + 1e-8)
            or np.any(flows[:, 5] < rates.sum(axis=1) - 1e-8)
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


def expected_settings(seed, speed, steps, params):
    expected = panel_settings(PLAN['panel'], seed, steps)
    expected.pop('fronthaul_buffer_s')
    expected.update(params, ue_speed=float(speed),
                    episode_seed=int(np.random.SeedSequence([seed, 2]).generate_state(1)[0]))
    return expected


def resource_peaks(rows, config):
    peaks = {p: max(r['peaks'][p] for r in rows) for p in PEAKS}
    if not np.all(np.array(list(peaks.values())) <= [config['radio']['power_w']+1e-6, 4,
                                                      1.000001, 1.000001, .001]):
        raise ValueError(f'Physical budget exceeded: {peaks}')
    return peaks


def paired(diff, indices):
    """Equal-weight the three speeds inside a layout before resampling layouts."""
    if diff.ndim != 2 or not np.isfinite(diff).all():
        raise ValueError('Expected finite differences by layout and speed')
    layout = diff.mean(axis=1)
    lo, hi = np.percentile(layout[indices].mean(axis=1), [2.5, 97.5])
    return dict(delta=float(layout.mean()), ci95=[float(lo), float(hi)],
                wins=int((layout > 0).sum()), by_speed=diff.mean(axis=0).tolist(),
                wins_by_speed=(diff > 0).sum(axis=0).tolist())


def markdown(result):
    names = sorted(result['methods'], key=lambda n: -result['methods'][n]['mbps'])
    speeds = ' | '.join(f'{s} m/s' for s in result['speeds'])
    lines = [
        '# 有限前传和信道老化下的 AP–UE 关联基线',
        '',
        f"确定性开发实验共 {result['runs']} 条 {result['seconds']:g} 秒轨迹，{len(result['layouts'])} 个独立布局。"
        f"按速度和布局等权平均。每条轨迹使用 {PLAN['windows']} 个决策窗口，控制器从 30 个 AP 中选站。",
        f"本次协议 {result['protocol']}，每站每方向 {PLAN['radio']['backhaul_lo']/1e6:g} Mbps，"
        f"固定单程时延 {PLAN['radio']['fronthaul_latency_ms']:g} ms。"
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
        f'| 前者减后者 | 均差 Mbps | 逐项 95% 区间 | 前者领先的布局数 | {speeds} |',
        '|---|---:|---:|---:|' + '---:|' * len(result['speeds'])]
    for label, d in result['paired'].items():
        lo, hi = d['ci95']
        detail = ' | '.join(f'{v:+.2f} ({w})' for v, w in zip(d['by_speed'], d['wins_by_speed']))
        lines.append(f"| {label} | {d['delta']:+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                     f"{d['wins']}/{len(result['layouts'])} | {detail} |")
    lines += [
        '', '各速度列为配对均差 Mbps，括号中是前者领先的布局数。'
        '在布局内先取三速均差，再按独立布局重采样 20,000 次，区间未作多重比较校正。'
        '本轮只建立基线，不能替代独立测试。',
        f"HybridUA 与同大小对照中大小不匹配的用户决策共 {result['unmatched_hybrid_sizes']} 个。",
        '', '## 前传开销与资源核对', '',
        '| 方法 | 下行数据 | 下行控制 | 其中下行 CSI | 上行控制 | 平均下行占用 | 交付副本/唯一交付 | 空行修复数 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n in names:
        m = result['methods'][n]
        f = [m['flow_mbps'][k] for k in FLOW]
        lines.append(f"| {n} | {f[0]:.2f} | {f[1]:.2f} | {f[3]:.2f} | {f[2]:.2f} | "
                     f"{m['dl_utilization']:.2%} | {f[5]/m['mbps']:.3f} | {m['repairs']} |")
    p = result['peaks']
    lines += ['', '链路流量为全网合计 Mbps。平均下行占用为数据与控制之和除以全网下行容量。'
              '交付副本按实际交付比特计权，'
              '其中不含已预取但尚未交付或被丢弃的数据。下行 CSI 已包含在下行控制中。',
              f"逐步最大功率 {p['power_w']:.8f} W，并发流数 {p['streams']:.0f}，"
              f"下行利用率 {p['dl_ratio']:.6f}，上行利用率 {p['ul_ratio']:.6f}，"
              f"最大记账误差 {p['bit_error']:.3g} bit。所有记录通过容差检查。",
              '', '## 信道老化与发射机会', '',
              '| 方法 | CSI 年龄 ms | 使用旧导频 | 忙碌 | 缓存占用 | 无数据 | 无及时 CSI | 流数受限 |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for n in names:
        m = result['methods'][n]
        loss = ' | '.join(f'{v:.2%}' for v in m['inactive_fraction'])
        lines.append(f"| {n} | {m['age_ms']:.3f} | {m['older_fraction']:.2%} | "
                     f"{m['busy']:.2%} | {m['mean_buffer']:.2%} | {loss} |")
    lines += ['', '每条轨迹内按实际发射的用户块计算导频至下行时间中心的平均年龄和旧导频占比。'
              '忙碌是下行占用达到 90% 的 AP 时间占比，缓存按每步末尾占用计。'
              '后三列按全部用户块计，依次排查缺少共同就绪数据、没有及时的匹配快照、未获全部成员的流。'
              '三项和活跃率合计 100%。各项再对轨迹等权平均。', '']
    return '\n'.join(lines)


def summarize(out):
    config = read(out / 'config.json')
    if (config['smoke'] or config['sweep'] or any(config[k] != v for k, v in PLAN.items())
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
            if len({(table[s, v, n]['scenario'], table[s, v, n]['links']) for n in names}) != 1:
                raise ValueError(f'Unpaired scenarios at {s}/{v}')
            counts = {n: check_trace(out / str(s) / str(v) / n, table[s, v, n], config)
                      for n in names}
            unmatched += int(np.count_nonzero(counts['hybrid'] != counts['hybrid-size']))
    peaks = resource_peaks(rows, config)
    methods, rates = {}, {}
    sample = read(out / str(seeds[0]) / str(speeds[0]) / names[0] / 'config.json')['settings']
    network_mbps = sample['num_aps'] * sample['backhaul_lo'] / 1e6
    if sample['backhaul_lo'] != sample['backhaul_hi']:
        raise ValueError('Main report requires homogeneous AP rates')
    for n in names:
        arm = [table[s, v, n] for s in seeds for v in speeds]
        rates[n] = np.array([r['mbps'] for r in arm]).reshape(len(seeds), len(speeds))
        means = {key: float(np.mean([r[key] for r in arm])) for key in
                 ('mbps', 'p05', 'aps_per_ue', 'active', 'switch', 'nonprefix',
                  'age_ms', 'older_fraction', 'busy', 'mean_buffer')}
        ue_blocks = arm[0]['seconds'] * 1000 / config['radio']['radio_block_ms'] * sample['num_agents']
        means['inactive_fraction'] = (np.mean([r['inactive_blocks'] for r in arm], axis=0)/ue_blocks).tolist()
        flows = {key: float(np.mean([r['flow_mbps'][key] for r in arm])) for key in FLOW}
        methods[n] = dict(means, by_speed=rates[n].mean(axis=0).tolist(), flow_mbps=flows,
                          dl_utilization=(flows[FLOW[0]] + flows[FLOW[1]]) / network_mbps,
                          repairs=sum(r['repairs'] for r in arm))
    indices = np.random.default_rng(640225).integers(len(seeds), size=(20000, len(seeds)))
    diffs = {f'{n} vs {other}': paired(rates[n] - rates[other], indices) for n, other in (
        ('hybrid', 'hybrid-size'), ('fairdiff-hybrid', 'hybrid'), ('fairdiff-top2', 'top2'),
        ('restricted2', 'top2'), ('restricted2', 'top1'), ('top2', 'top1'), ('capa80', 'capa97'))}
    result = dict(protocol=config['protocol'], runs=len(rows), seconds=rows[0]['seconds'], speeds=speeds, layouts=seeds,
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
