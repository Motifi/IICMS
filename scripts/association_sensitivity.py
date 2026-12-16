"""Verify transport sweeps with matched trajectories, observations and requests."""
import argparse
from pathlib import Path

import numpy as np

from scripts.association_report import check_trace, read, resource_peaks
from scripts.association_study import FLOW, PLAN, ROOT, hashes, radio_settings, write


def late_requests(x, capacity, antennas, params):
    """Full cooperative matrix exchange for the requested graph without any backlog."""
    edges = x.transpose(0, 2, 1) @ x
    ids = np.arange(x.shape[-1])
    edges[:, ids, ids] = False
    degree = edges.sum(axis=2)
    message_bits = 8 * (16 + 4 * x.shape[1] * antennas)
    message_ms = message_bits * 1000 / np.asarray(capacity)
    last_upload = np.where(edges, message_ms, 0.).max(axis=2)
    data_ms = params['radio_block_ms'] - params['pilot_symbols'] * params['pilot_symbol_us'] / 1000
    deadline = data_ms * (1 - params['downlink_data_fraction'])
    fixed_ms = 2 * params['fronthaul_latency_ms'] + params['processing_ms']
    late_ap = last_upload + fixed_ms + degree * message_ms > deadline + 1e-10
    return (x.sum(axis=2) > 1) & (x & late_ap[:, None, :]).any(axis=2)


def matched_table(rows, config):
    profiles = config['sensitivity']['profiles']
    expected = {(p, s, v, m) for p in profiles for s in config['layouts']
                for v in config['speeds'] for m in config['methods']}
    table, scenes, links = {}, {}, {}
    for r in rows:
        p, s, v, m = (r[k] for k in ('profile', 'seed', 'speed', 'method'))
        table[p, s, v, m] = r
        if scenes.setdefault((s, v), r['scenario']) != r['scenario']:
            raise ValueError(f'Unpaired scenario at {s}/{v}')
        if links.setdefault((p, s), r['links']) != r['links']:
            raise ValueError(f'Unpaired capacities at {p}/{s}')
    if len(rows) != len(expected) or set(table) != expected:
        raise ValueError('Missing or duplicate sweep trajectories')
    return table


def aggregate(arm, reference, speeds):
    rates = np.array([r['mbps'] for r in arm])
    base = np.array([r['mbps'] for r in reference])
    delta = rates - base
    means = {k: float(np.mean([r[k] for r in arm])) for k in
             ('mbps', 'active', 'age_ms', 'older_fraction', 'busy', 'mean_buffer', 'p05')}
    return dict(means, by_speed=rates.reshape(-1, len(speeds)).mean(axis=0).tolist(),
                delta=float(delta.mean()), max_abs_delta=float(np.max(np.abs(delta))),
                max_abs_pct=float(100 * np.max(np.abs(delta / base))),
                csi_mbps=float(np.mean([r['flow_mbps']['fronthaul_csi_dl_bits'] for r in arm])))


def markdown(result):
    speeds = result['speeds']
    rows = [
        '# 有限前传与信道老化的配对实验',
        '',
        f"{result['runs']} 条确定性开发轨迹，{len(result['layouts'])} 个独立布局，"
        f"每条 {result['seconds']:g} 秒，包含从单站开始的启动过程。"
        '同一方法的各组布局、速度、衰落、已到达增益与逐窗口选站均已核对一致。',
        '各速度和布局等权。各组定义及前传口径见[场景说明](../../ASSOCIATION_SCENARIO.md)。',
        '',
        '## 全网唯一交付速率与发射时实际使用的 CSI',
        '',
        '| 方法 | 场景 | ' + ' | '.join(f'{v} m/s' for v in speeds)
        + ' | 均值 | 相对 main 的均差 | 平均年龄 ms | 旧导频 | 预计超时请求 | 下行忙碌 | 缓存占用 | 活跃 |',
        '|---|---|' + '---:|' * (len(speeds)+8),
    ]
    for name, profiles in result['methods'].items():
        for profile, a in profiles.items():
            detail = ' | '.join(f'{v:.2f}' for v in a['by_speed'])
            rows.append(f"| {name} | {profile} | {detail} | {a['mbps']:.2f} | {a['delta']:+.2f} | "
                        f"{a['age_ms']:.3f} | {a['older_fraction']:.2%} | {a['late_request']:.2%} | {a['busy']:.2%} | "
                        f"{a['mean_buffer']:.2%} | {a['active']:.2%} |")
    q = [arm['quad4'] for arm in result['methods'].values()]
    rows += [
        '', '速率及均差单位为 Mbps。每条轨迹内按发射中的用户块统计导频年龄和旧导频比例，'
        '包含单站。预计超时请求以全部用户决策为分母，按请求矩阵计算无排队时仍赶不上本块的比例，'
        '假设所有需要交换的站都上传成功。下行忙碌为服务量达到预算 90% 的 AP 时间占比，缓存按步末计算。'
        '活跃为实际发射的用户块占比。容量会同时改变 CSI 串行化时间与可用负载预算。',
        '', '## 积分精度与资源检查', '',
        f"四点与两点积分逐轨迹比较，最大绝对差 {max(a['max_abs_delta'] for a in q):.3f} Mbps，"
        f"最大相对差 {max(a['max_abs_pct'] for a in q):.3f}%。"
        '这里只检查数值敏感性。短轨迹不能代表稳态性能或独立测试。',
        f"所有轨迹通过功率、流数、双向前传和副本记账检查。"
        f"最大记账误差为 {result['peaks']['bit_error']:.3g} bit。", '',
    ]
    return '\n'.join(rows)


def summarize(out):
    config = read(out / 'config.json')
    spec = PLAN['sensitivity']
    expected = PLAN | {k: spec[k] for k in ('layouts', 'windows', 'methods')}
    if (config['smoke'] or not config['sweep'] or any(config[k] != v for k, v in expected.items())
            or config['execution'] != 'deterministic' or config['flow'] != list(FLOW)
            or read(out / 'source_sha256.json') != hashes()):
        raise ValueError('Expected matching sensitivity sources and protocol')
    rows = read(out / 'runs.json')
    table = matched_table(rows, config)
    peaks = resource_peaks(rows, config)
    seeds, speeds = spec['layouts'], config['speeds']
    methods = {}
    for name in spec['methods']:
        late = {p: [] for p in spec['profiles']}
        for s in seeds:
            for v in speeds:
                reference = None
                for p in spec['profiles']:
                    path = out / p / str(s) / str(v) / name
                    check_trace(path, table[p, s, v, name], config, p)
                    with np.load(path / 'trace.npz', allow_pickle=False) as trace:
                        inputs = trace['gain'], trace['requested']
                        antennas = read(path / 'config.json')['settings']['antennas_per_ap']
                        late[p].append(late_requests(inputs[1], trace['capacity'], antennas,
                                                     radio_settings(p)).mean())
                    if reference is None:
                        reference = inputs
                    elif any(not np.array_equal(x, y) for x, y in zip(reference, inputs)):
                        raise ValueError(f'Unmatched observations or decisions at {p}/{s}/{v}/{name}')
        arms = {p: [table[p, s, v, name] for s in seeds for v in speeds] for p in spec['profiles']}
        methods[name] = {p: dict(aggregate(arm, arms['main'], speeds), late_request=float(np.mean(late[p])))
                         for p, arm in arms.items()}
    result = dict(protocol=config['protocol'], runs=len(rows), layouts=seeds, speeds=speeds,
                  seconds=rows[0]['seconds'], methods=methods, peaks=peaks)
    write(out / 'summary.json', result)
    (out / 'RESULTS_ZH.md').write_text(markdown(result), encoding='utf8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'analysis_outputs' / (PLAN['protocol']+'-sweep'))
    result = summarize(parser.parse_args().output)
    print(result['runs'], 'paired trajectories verified. Maximum resource use', result['peaks'])
