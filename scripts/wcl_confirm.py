"""Register a single analysis and immutable set of trials before confirmation.

The register command rechecks the validation time series and every referenced
checkpoint. The run command verifies the lock and may resume an interruption
using saved, hash-verified trials. It never chooses a method from these data.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.peer_control import digest, write
from scripts.wcl_audit import audit
from scripts.wcl_data import PLAN
from scripts.wcl_eval import build, code, configuration, execute, fingerprint
from scripts.wcl_policy import read
from scripts.wcl_stats import analyse, load_rows, panel, validation


PANELS = ('confirmation','stress','offset')


def extras():
    return [Path(__file__), *(ROOT/f'scripts/wcl_{n}.py' for n in
            ('stats','fit','teacher','distill','adapt','latency','audit'))]


def check_design(design):
    """Fix the reference actions and information sets, not just the labels."""
    selected,primary = design['selected'],design['primary']
    recipes = design['recipes']
    names = [r['name'] for r in recipes]
    by_name = {r['name']:r for r in recipes}
    if (len(set(names))!=len(names) or selected not in names or len(primary)!=3
            or len(set([selected,*primary]))!=4 or not set(primary)<=set(names)):
        raise ValueError('Expected one proposal and three distinct primary controls')
    for i,name in enumerate(primary):
        r = by_name[name]
        if (r['start']!=('st','greedy','pair-st')[i] or r.get('taps',64)!=(0,0,192)[i]
                or r.get('precoder',{})!={'spatial':'reference','allocation':'equal'}
                or r.get('response') or r.get('predictor','common')!='common'
                or r.get('floor',.001)!=.001 or r.get('suppress_cb',False)):
            raise ValueError('The three primary controls must match their registered definitions')
    for label,speeds,profile,panel_name in [('stress',[12,24],'mixed96','stress'),
                                            ('offset',[15,29],'offset-plus','main')]:
        if label not in design or not design[label]['recipes']:
            raise ValueError(f'Missing held-out {label} comparison')
        group = design[label]
        choices = {r['name']:r for r in group['recipes']}
        if (len(choices)!=len(group['recipes']) or choices.get(selected)!=by_name[selected]
                or len(group['contrasts'])!=3 or len(set([selected,*group['contrasts']]))!=4
                or not set(group['contrasts'])<=set(choices) or group['speeds']!=speeds
                or group['profile']!=profile or group['panel']!=panel_name):
            raise ValueError(f'Invalid held-out {label} comparison')
        for k in set(choices)&set(by_name):
            if by_name[k]!=choices[k]:
                raise ValueError('A repeated name must identify the same policy across panels')
        by_name.update(choices)


def matrix(design,which):
    plan = read(PLAN)
    check_design(design)
    if which=='confirmation':
        target = plan['confirmation']
        lo,hi = plan['data']['confirmation_range']
        speeds,panel_name,profile,recipes = plan['primary_speeds_mps'],plan['panel'],'base',design['recipes']
        if hi-lo+1!=target['layouts']:
            raise ValueError('Inconsistent panel size')
    elif which in ('stress','offset'):
        # Additional sensitivity panel registered after development diagnoses
        # and before validation. The initial stage file is preserved verbatim.
        lo,hi = plan['data']['stress_confirmation_range'] if which=='stress' else (31541000,31541009)
        target = plan['confirmation']
        s = design[which]
        speeds,panel_name,profile,recipes = s['speeds'],s['panel'],s['profile'],s['recipes']
    else:
        raise ValueError('Unknown study')
    return configuration(which,recipes,list(range(lo,hi+1)),speeds,plan['training_seeds'],
                         target['steps'],panel_name,profile)


def gate(validation_root,design):
    check_design(design)
    cfg,rows = load_rows(validation_root)
    expected = build('validation',cfg['recipes'],cfg['layouts'],cfg['speeds'],cfg['train_seeds'],
                     cfg['steps'],cfg['panel'],cfg['profile'])
    if cfg!=expected or code()!=read(validation_root/'source_sha256.json'):
        raise ValueError('Validation did not use the frozen implementation')
    by_name = {r['name']:r for r in cfg['recipes']}
    if any(by_name.get(r['name'])!=r for r in design['recipes']):
        raise ValueError('The full main matrix must have been evaluated in validation')
    result = validation(panel(cfg,rows),cfg['speeds'],design['selected'],design['primary'])
    if not result['passed']:
        raise ValueError(f'Validation failed {result}')
    return result


def model_files(matrices):
    """Bind both the files used for inference and the relevant training records."""
    files = {}
    for cfg in matrices.values():
        for arm in cfg['arms']:
            for ref in (arm['actor'],arm['response']):
                if ref is None or 'path' not in ref:
                    continue
                path = ROOT/ref['path']
                if digest(path)!=ref['sha256']:
                    raise ValueError(f'Inconsistent policy identity {path}')
                files[ref['path']] = ref['sha256']
                for directory in (path.parent,path.parent.parent,path.parent.parent.parent):
                    for name in ['completed.json','config.json','source_sha256.json','history.json']:
                        p = directory/name
                        if p.is_file():
                            files[p.relative_to(ROOT).as_posix()] = digest(p)
    return files


def register(root, specification, validation_root):
    design = read(specification)
    if root.exists():
        raise ValueError('Will not replace an existing registration')
    approval = gate(validation_root,design)
    matrices = {k:matrix(design,k) for k in PANELS}
    layouts = [i for cfg in matrices.values() for i in cfg['layouts']]
    if len(layouts)!=len(set(layouts)):
        raise ValueError('Confirmation panels must use disjoint layouts')
    sign = dict(timestamp=datetime.now(timezone.utc).isoformat(),plan=digest(PLAN),
                design=digest(specification),validation=digest(validation_root/'completed.json'),
                sources=code(extras()),files=model_files(matrices),training=audit(),gate=approval,
                matrices={k:fingerprint(c) for k,c in matrices.items()})
    root.mkdir(parents=True,exist_ok=False)
    write(root/'design.json',design)
    for k,c in matrices.items():
        write(root/f'{k}.json',c)
    sign['copy'] = digest(root/'design.json')
    write(root/'lock.json',sign)
    return digest(root/'lock.json')


def verify_lock(root,signature):
    if digest(root/'lock.json')!=signature:
        raise ValueError('Wrong registration hash')
    lock = read(root/'lock.json')
    if (not lock['gate']['passed'] or digest(PLAN)!=lock['plan'] or code(extras())!=lock['sources']
            or digest(root/'design.json')!=lock['copy']):
        raise ValueError('Design, gate or code drift')
    design = read(root/'design.json')
    frozen = {}
    for k in PANELS:
        stored = read(root/f'{k}.json')
        if stored!=matrix(design,k) or fingerprint(stored)!=lock['matrices'][k]:
            raise ValueError(f'Changed {k} assignment')
        frozen[k] = stored
    if lock['files']!=model_files(frozen) or lock['training']!=audit(deep=False):
        raise ValueError('Checkpoint or sidecar drift')
    return design,frozen


def run(root,signature,jobs,mask):
    design,matrices = verify_lock(root,signature)
    for k,cfg in matrices.items():
        out = root/k
        if (out/'completed.json').exists():
            if load_rows(out)[0]!=cfg:
                raise ValueError('Unrelated completed panel')
        else:
            execute(out,cfg,jobs,mask,extras())
        verify_lock(root,signature)
        print(k,'complete',flush=True)
    # Open results only after all panels have completed.
    for k,cfg in matrices.items():
        out = root/f'{k}-analysis'
        contrasts = design['primary'] if k=='confirmation' else design[k]['contrasts']
        if not out.exists():
            # A failed analysis must never cause a rerun of a physical trial.
            with tempfile.TemporaryDirectory(dir=root) as temp:
                folder = Path(temp)/'analysis'
                analyse(root/k,folder,design['selected'],contrasts)
                folder.rename(out)
        record = read(out/'analysis.json')
        if (record['study']!=digest(root/k/'completed.json') or record['selected']!=design['selected']
                or record['primary']!=contrasts or record['source']!=digest(ROOT/'scripts/wcl_stats.py') or
                any(digest(out/f)!=h for f,h in record['hashes'].items())):
            raise ValueError('Incomplete or incompatible analysis')
    write(root/'completed.json',dict(signature=signature,
          hashes={k:digest(root/k/'completed.json') for k in matrices},
          analysis={k:digest(root/f'{k}-analysis/analysis.json') for k in matrices}))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    commands = p.add_subparsers(dest='command',required=True)
    reg = commands.add_parser('register')
    reg.add_argument('--design',type=Path,required=True)
    reg.add_argument('--validation',type=Path,required=True)
    run_parser = commands.add_parser('run')
    run_parser.add_argument('--signature',required=True)
    run_parser.add_argument('--jobs',type=int,default=1)
    run_parser.add_argument('--affinity',type=int)
    a = p.parse_args()
    if a.command=='register':
        print(register(a.root,a.design,a.validation))
    else:
        run(a.root,a.signature,a.jobs,a.affinity)
