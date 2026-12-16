"""Cross-check HybridUA membership against pinned, independently obtained source.

Pass a local PhuLai/hybrid-cell-free checkout at the commit below. Only
association functions from these three reviewed files are evaluated. We stop
before any pilot/SE processing and supply fixed CPU assignments to both sides.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from utils.association import hybrid_ua

COMMIT = '5502ef6c797fda0262c380ccffe20158e7975c7f'
SHA256 = {
    'algorithms/HybridUA.py': '748461c2f80cf5cbc4cd150d9881e58a964e1eae674be20cbdae307a7e01e6b3',
    'utilities/utils.py': 'cc4cc5c53f79f8e9896f8ddb97fe6c2e6f7511758aba006e2d53cb1dc40250b4',
    'utilities/utils_comms.py': 'b2c17e74bfea16445aef128d0e38cf855428f70f0ce050e402fffd1dc168792a',
}


def author_selector(root):
    namespace = dict(np=np)
    for path, wanted in SHA256.items():
        raw = (root / path).read_bytes().replace(b'\r\n', b'\n')
        if hashlib.sha256(raw).hexdigest() != wanted:
            raise ValueError(f'Unexpected upstream source: {path}')
        tree = ast.parse(raw, filename=path)
        keep = []
        for f in tree.body:
            if not isinstance(f, ast.FunctionDef):
                continue
            if f.name == 'allocate_UEs_to_CPUs':
                # Preserve the complete association loop. Remove the pilot
                # call, algorithm label, and downstream AlgorithmResult import.
                loop = next(i for i, stmt in enumerate(f.body) if isinstance(stmt, ast.For))
                f.body = [s for s in f.body[:loop+1] if not (isinstance(s, ast.Assign)
                          and isinstance(s.targets[0], ast.Name)
                          and s.targets[0].id in ('pilot_index', 'algo'))]
                f.body.append(ast.Return(value=ast.Name(id='D', ctx=ast.Load())))
            elif f.name not in ('get_APs_associated_with_CPU', 'get_APs_associated_with_CPUs',
                                'get_top_APs_contribute_threshold_LSF', 'db2pow', 'get_CPUs_gains',
                                'calculate_z_scores', 'is_k_cell_center', 'allocate_UE_to_APs'):
                continue
            keep.append(f)
        tree.body = keep
        exec(compile(ast.fix_missing_locations(tree), path, 'exec'), namespace)
    namespace['utils'] = namespace['utils_comms'] = SimpleNamespace(**namespace)

    def select(db, groups):
        return namespace['allocate_UEs_to_CPUs'](
            db.T, np.empty(4), None, None, groups, 10, 200, None, .4, .95,
            None, None, None, 2, False).T.astype(bool)
    return select


def run(root, seed, draws):
    reference = author_selector(root)
    rng = np.random.default_rng(seed)
    results = []
    for users, aps, cpus in [(50, 200, 40), (30, 30, 6)]:
        errors = links = 0
        for _ in range(draws):
            db = rng.normal(0., 18., size=(users, aps))
            group = rng.permutation(np.arange(aps) % cpus)
            expected = reference(db, group)
            actual = hybrid_ua(10. ** (db / 10.), group)
            errors += int(np.count_nonzero(expected != actual))
            links += int(expected.sum())
        results.append(dict(users=users, aps=aps, groups=cpus, matrices=draws,
                            entries=draws * users * aps, selected=links, differences=errors))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkout', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = dict(protocol='hybrid-ua-link-replay-v1', commit=COMMIT, seed=640224, draws=100,
                  numpy=np.__version__, upstream='https://github.com/PhuLai/hybrid-cell-free')
    results = run(args.checkout, config['seed'], config['draws'])
    hashes = {f'upstream/{p}': h for p, h in SHA256.items()}
    for p in ('scripts/association_hybrid_check.py', 'utils/association.py'):
        hashes[p] = hashlib.sha256((Path(__file__).resolve().parents[1] / p).read_bytes()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    for name, obj in [('config', config), ('source_sha256', hashes), ('summary', results)]:
        (args.output / f'{name}.json').write_text(json.dumps(obj, indent=2), encoding='utf8')
    print(results)
    if any(r['differences'] for r in results):
        raise SystemExit('HybridUA membership mismatch')
