"""Recompute single-UE correction gains on the same reserved training layouts."""
import argparse
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.motion_credit import features
from scripts.peer_credit import load_estimator
import numpy as np
import torch
from torch.nn import functional as F


BASE = ROOT / 'analysis_outputs/peer-motion-v1'
BANK = BASE / 'mix'
NET = BASE / 'net'
LEGACY = ROOT / 'analysis_outputs/peer-control-development-v1/credit-v2'
ARCHIVE = ROOT / 'analysis_outputs/peer-light-v1/confirm'
SPEEDS = [0, 3, 5, 10, 15, 20, 25, 30]
CANDIDATES = [8, 4, 0, 1, 5]
MARGIN = 1.


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def sha(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def provenance():
    inputs = [Path(__file__), ROOT/'scripts/peer_credit.py', ROOT/'scripts/peer_features.py',
              ROOT/'scripts/motion_data.py', ROOT/'scripts/motion_credit.py',
              ROOT/'configs/motion_stages.json', ARCHIVE/'config.json', ARCHIVE/'frozen.json',
              BANK/'bank.npz', BANK/'completed.json', NET/'estimator.pt', NET/'audit.json',
              NET/'labels.npz', NET/'completed.json', LEGACY/'features.pt']
    for folder in (BANK, NET, LEGACY):
        inputs.extend([folder/'config.json', folder/'source_sha256.json'])
    return {p.relative_to(ROOT).as_posix():sha(p) for p in inputs}


def validate_plan(hashes):
    bank, net = read(BANK/'config.json'), read(NET/'config.json')
    old, frozen = read(LEGACY/'config.json'), read(ARCHIVE/'config.json')
    training = read(ROOT/'configs/motion_stages.json')['training']
    require(training['credit_check'] == [27600200, 27600239] and training['speeds'] == SPEEDS
            and training['demonstrations'] == [27600000, 27600199], 'Wrong calibration panel')
    require(bank['protocol']=='motion-credit-v1' and bank['actions']==CANDIDATES
            and bank['columns']==['system','focal'] and bank['last']=='greedy'
            and bank['panel']=='main' and bank['period']==10 and bank['history']==4,
            'Unexpected intervention design')
    require(bank['tasks']==[[27600000+i, SPEEDS[i % 8], 20] for i in range(240)],
            'Expected 240 balanced training layouts')
    require(net['protocol']=='motion-labels-v1' and net['margin']==MARGIN
            and net['uncertainty']==0. and net['count']==4000 and net['holdout']==40
            and net['source']==read(BANK/'completed.json')['sha256']==
            hashes[(BANK/'bank.npz').relative_to(ROOT).as_posix()]
            and sha(NET/'labels.npz')==read(NET/'completed.json')['sha256'], 'Label mismatch')
    require(old['protocol']=='peer-credit-v1' and old['source']['panel']=='main'
            and old['source']['period']==10 and old['source']['seeds']==list(range(86000,86096))
            and frozen['margin']==MARGIN and frozen['model_sha256']==sha(LEGACY/'features.pt')
            and sha(ARCHIVE/'config.json')==read(ARCHIVE/'frozen.json')['config.json'],
            'Wrong legacy correction')
    for folder, scripts in [(LEGACY, ('peer_credit', 'peer_features')),
                            (NET, ('motion_credit', 'motion_data')),
                            (BANK, ('motion_data', 'peer_features'))]:
        source = read(folder/'source_sha256.json')
        for script in scripts:
            key = f'scripts/{script}.py'
            require(source[key]==hashes[key], 'Source mismatch: '+key)
    return net['count']


def gains(actions, old, user, outcomes):
    """Lookup against the full bank action order, including unchanged greedy decisions."""
    i = np.arange(len(user))
    k = actions[i, user]
    changed = k != old[i, user]
    indices = np.full(len(user), len(CANDIDATES))
    for j, action in enumerate(CANDIDATES):
        indices[changed & (k==action)] = j
        same = old[i, user]==action
        np.testing.assert_array_equal(outcomes[same, j], outcomes[same, -1])
    require(np.all((indices < len(CANDIDATES)) == changed), 'Missing intervention outcome')
    return outcomes[i, indices] - outcomes[:, -1], changed


def estimate(x, train):
    """Replay the five saved MLPs independently of the label selection and audit code."""
    ck = torch.load(NET/'estimator.pt', map_location='cpu', weights_only=True)
    z = features(train)
    torch.testing.assert_close(z.mean(0), ck['mean'])
    torch.testing.assert_close(z.std(0).clamp_min(.02), ck['std'])
    inputs = ((features(x)-ck['mean'])/ck['std']).clamp(-4., 4.)
    outputs = []
    for model in ck['estimators']:
        h = inputs
        for i in (0, 2, 4):
            h = F.linear(h, model[f'{i}.weight'], model[f'{i}.bias'])
            if i < 4:
                h = F.silu(h)
        outputs.append(10*h)
    return torch.stack(outputs).numpy()


def decide(scores, old):
    top = np.argmax(scores, axis=-1)
    high = scores.max(axis=-1)
    return np.where(high > MARGIN, np.asarray(CANDIDATES)[top], old), high


def paired_interval(x):
    """Five layout means. Enumerate all equally likely ordered bootstrap draws."""
    require(x.shape==(5,), 'Need five layouts per speed')
    indices = np.asarray(list(itertools.product(range(5), repeat=5)))
    return np.percentile(x[indices].mean(1), [2.5, 97.5])


@torch.inference_mode()
def compare(n):
    with np.load(BANK/'bank.npz') as bank:
        for key, values in [('layout', np.arange(27600000,27600240)),
                            ('speed', np.tile(SPEEDS, 30))]:
            np.testing.assert_array_equal(bank[key], np.repeat(values, 20))
        all_users = bank['user']
        expected = [np.random.default_rng([s, 127]).permutation(30)[:20]
                    for s in range(27600000,27600240)]
        np.testing.assert_array_equal(all_users, np.concatenate(expected))
        x = torch.from_numpy(bank['x'])
        pred = estimate(x[n:], x[np.arange(n),all_users[:n]])
        legacy = x[n:,:,-1,:,:26].reshape(-1,5,26)
        old, user, out = (bank[k][n:] for k in ('action','user','outcome'))
        layout, speed = bank['layout'][n:], bank['speed'][n:]
    require(out.shape==(800,6,2) and pred.shape==(5,800,30,5)
            and np.isfinite(out).all() and np.isfinite(pred).all(), 'Invalid bank')
    predict, candidates = load_estimator(LEGACY/'features.pt')
    require(candidates.tolist()==CANDIDATES[:4], 'Wrong legacy actions')
    scores = torch.cat([predict(part) for part in legacy.split(4096)]).reshape(800,30,4).numpy()
    methods = [('legacy', scores), ('new', pred.mean(0)), ('new4', pred.mean(0)[...,:4])]
    results = {}
    for name, scores in methods:
        labels, high = decide(scores, old)
        delta, changed = gains(labels, old, user, out)
        results[name] = dict(labels=labels, delta=delta, changed=changed,
                             predicted=high[np.arange(len(user)), user]*changed)
    new = results['new']
    with np.load(NET/'labels.npz') as f:
        np.testing.assert_allclose(pred, f['predictions'][:, n:], rtol=1e-5, atol=2e-5)
        np.testing.assert_array_equal(new['labels'], f['labels'][n:])
        np.testing.assert_array_equal(new['changed'], f['revised'][n:])
    audit = read(NET/'audit.json')
    rows = []
    for v in SPEEDS:
        idx = speed==v
        entry = audit[str(v)]
        require(int(idx.sum())==entry['cases']==100 and new['changed'][idx].sum()==entry['changed'],
                'Wrong holdout counts')
        np.testing.assert_allclose(np.bincount(new['labels'][idx].ravel(), minlength=9)/3000.,
                                   entry['shares'], rtol=0., atol=1e-7)
        np.testing.assert_allclose([new['delta'][idx,0].mean(), new['predicted'][idx].mean()],
                                   [entry['actual_mbps'], entry['predicted_mbps']], rtol=0., atol=2e-5)
        ids = np.unique(layout[idx])
        row = dict(speed=v, layouts=len(ids), cases=int(idx.sum()))
        means = {}
        for name, record in results.items():
            y = record['delta'][:, 0]
            means[name] = np.array([y[layout==s].mean() for s in ids])
            lo, hi = paired_interval(means[name])
            row.update({name+'_'+k: val for k,val in dict(
                changes=int(record['changed'][idx].sum()), predicted=record['predicted'][idx].mean(),
                actual=means[name].mean(), lo95=lo, hi95=hi,
                jt_fraction=(record['labels'][idx]<4).mean()).items()})
        for method in ('new', 'new4'):
            d = means[method] - means['legacy']
            lo, hi = paired_interval(d)
            focal = (results[method]['delta'][idx,1]-results['legacy']['delta'][idx,1]).mean()
            row.update({method+'_vs_legacy_'+k: val for k,val in dict(
                mean=d.mean(), lo95=lo, hi95=hi, wins=int((d>0).sum()), focal=focal,
                others=d.mean()-focal).items()})
        rows.append(row)
    return rows


def report(rows):
    text = ['# 同一保留集上的单用户教师校正', '',
            '使用 27600200–27600239 共 40 个训练诊断布局。每速度 5 个布局，每布局取 20 个连续的 100 ms 窗口，每窗口预选一名不同用户。其余 29 人保持强贪心动作，共用同一随机实现。以下均值包含未修改动作的零增益。各速度用不同布局，不做跨速度配对。', '',
            '单位为 Mbps。旧版是 15 m/s 校正器，新版为混合速度校正器，二者都要求预测净增严格大于 1 Mbps。两列“改动”各以 100 个焦点样本为分母。括号为新版减旧版的布局配对 95% 百分位区间，胜出数按布局均值计。', '',
            '| m/s | 旧改动 | 新改动 | 旧对贪心 | 新对贪心 | 新减旧 [95%] | 胜出 | 同四候选新减旧 |',
            '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        text.append('| {speed} | {legacy_changes} | {new_changes} | {legacy_actual:+.3f} | '
                    '{new_actual:+.3f} | {new_vs_legacy_mean:+.3f} '
                    '[{new_vs_legacy_lo95:+.3f}, {new_vs_legacy_hi95:+.3f}] | '
                    '{new_vs_legacy_wins}/5 | {new4_vs_legacy_mean:+.3f} |'.format(**r))
    text += ['', '旧候选为 NC、CB-L2、JT-L2、JT-L3。新版多一个 CB-L3。同四候选列仅在推断时去掉第五个输出，保留原始训练。各教师的特征、拟合样本、网络和候选仍有差异，无法把差值单独归因于速度特征。', '',
             '先在布局内对 20 个样本取平均，再枚举全部 3,125 种等概率有放回布局抽样。区间为逐速度边际区间，只有五个布局，无法可靠估计总体尾部。固定教师与示范库，不能将单用户差值乘以用户数或视为闭环策略增益。', '',
             '从权重重新计算预测，复核训练部分的标准化参数、保留集全部标签、焦点改动、九动作份额、预测和实际收益。'
             '[完整比较](comparison.csv) 中 predicted 为发生改动时的预测值在全部焦点样本上的均值，actual 为重放得到的系统差，'
             'focal 和 others 分别给出本人和其他 29 人的贡献。jt_fraction 对全部 30 人的示范标签统计。', '',
             '复现命令（新建输出目录）', '',
             '```powershell', '.venv/Scripts/python.exe -B scripts/motion_calibration.py '
             '--root analysis_outputs/peer-motion-v1/calibration-repeat', '```']
    return '\n'.join(text)+'\n'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=BASE/'calibration')
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    before = provenance()
    n = validate_plan(before)
    rows = compare(n)
    require(before==provenance(), 'Source drift')
    args.root.mkdir(exist_ok=False, parents=True)
    config = dict(protocol='motion-single-user-calibration-v1', speeds=SPEEDS,
                  training_rows=n, holdout_layouts=list(range(27600200,27600240)),
                  assignment='speed index = layout modulo 8', per_layout=20, duration_s=.1,
                  execution='deterministic single-UE intervention in greedy background',
                  old_actions=CANDIDATES[:4], new_actions=CANDIDATES, margin_mbps=MARGIN,
                  bootstrap='paired layout exact enumeration, marginal percentile 95%',
                  draws=3125, numpy=np.__version__, torch=torch.__version__, threads=1,
                  audit='matched held-out scores, labels, switches, shares, predicted and realized gains')
    for key, value in [('config',config), ('source_sha256',before)]:
        (args.root/(key+'.json')).write_text(json.dumps(value, indent=2)+'\n', encoding='utf8')
    with (args.root/'comparison.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.root/'readme.md').write_text(report(rows), encoding='utf8')
    for row in rows:
        print(row['speed'], row['legacy_actual'], row['new_actual'], row['new_vs_legacy_mean'],
              row['new_vs_legacy_lo95'], row['new_vs_legacy_hi95'])


if __name__=='__main__':
    main()
