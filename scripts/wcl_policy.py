"""Reproducible policy construction for the held-decision mobility study."""
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import re

import numpy as np

from scripts.peer_control import BASELINES, ROOT, digest
from scripts.wcl_beams import Precoders
from scripts.wcl_data import context
from scripts.wcl_predict import ReportSpeed
from scripts.wcl_value import State, Utility, improve
from scripts.wcl_window import Radio, rule
from utils.peer_baselines import FIXED

PRIOR = ROOT / 'analysis_outputs/peer-motion-v1'
STUDY = ROOT / 'analysis_outputs/wcl-v2'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def checked(path, sha):
    if digest(path) != sha:
        raise ValueError(f'Hash mismatch for {path}')
    return dict(path=path.resolve().relative_to(ROOT).as_posix(), sha256=sha)


def resolve_actor(name, seed):
    if name in BASELINES + FIXED:
        return dict(name=name)
    if name.startswith('adapt/'):
        if not re.fullmatch(r'adapt/[a-zA-Z0-9_-]+/(st|mlp)',name):
            raise ValueError('Invalid adapted control')
        _,folder,kind = name.split('/')
        root = STUDY/folder
        metadata = read(root/'completed.json')
        key = f'{seed}/{kind}/completed.json'
        for f in ('config.json','source_sha256.json',key):
            checked(root/f,metadata['hashes'][f])
        info = read(root/key)
        if info['kind']!=kind or info['seed']!=seed:
            raise ValueError('Wrong adapted policy')
        return dict(name=name,kind=kind,seed=seed,stage='final',fit_sha256=digest(root/'completed.json'),
                    **checked(root/str(seed)/kind/'final.pt',info['sha256']))
    if name.startswith('student/'):
        if not re.fullmatch(r'student/[a-zA-Z0-9_-]+/(graph|dense)',name):
            raise ValueError('Invalid student requested')
        _,folder,kind = name.split('/')
        root = STUDY/folder/kind
        ref = read(root/'completed.json')
        for k in ('config.json','source_sha256.json',f'{seed}/completed.json'):
            checked(root/k,ref['hashes'][k])
        meta = read(root/f'{seed}/completed.json')
        if meta['kind']!=kind or meta['seed']!=seed or meta['selection']!='fixed final':
            raise ValueError('Student mismatch')
        return dict(name=name, kind=kind, seed=seed, fit_sha256=digest(root/'completed.json'),
                    **checked(root/f'{seed}/final.npz',meta['sha256']))
    kind = name.removesuffix('_init').removeprefix('pair-')
    if kind not in ('mlp', 'st', 'gru', 'current', 'blind_speed'):
        raise ValueError(f'Unknown policy {name}')
    stage = 'init' if name.endswith('_init') else 'final'
    fit = 'paired' if name.startswith('pair-') else ('time-fit' if kind in ('gru', 'current') else 'fit')
    root = PRIOR/fit/str(seed)/kind
    sha = read(root/'completed.json')['hashes'][stage]
    return dict(name=name, kind=kind, stage=stage, seed=seed, **checked(root/f'{stage}.pt', sha))


def resolve_response(name, seed):
    if name == 'analytic':
        return dict(name=name)
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
        raise ValueError('Invalid response filename')
    root = STUDY/name
    meta = read(root/'completed.json')
    for key in ('config.json', 'source_sha256.json', f'{seed}/completed.json'):
        checked(root/key, meta['hashes'][key])
    model = read(root/f'{seed}/completed.json')
    if model['selection'] != 'fixed final' or model['seed'] != seed:
        raise ValueError('Expected a fixed final response model')
    return dict(name=name, fit_sha256=digest(root/'completed.json'),
                taps=read(root/'config.json')['radio']['taps'],
                **checked(root/f'{seed}/final.npz', model['sha256']))


def radio(spec):
    return Radio(taps=spec['taps'], floor=spec['floor'], precoder=Precoders(**spec['precoder']))


def expand(recipe, seeds):
    """Expand a short, explicit recipe into one self-contained entry per random seed."""
    name, start = recipe['name'], recipe['start']
    if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
        raise ValueError('Invalid arm name')
    allowed = {'name','start','response','rounds','choices','tolerance','taps','floor','precoder'}
    if set(recipe) - allowed:
        raise ValueError(f'Unknown settings {set(recipe)-allowed}')
    taps = recipe.get('taps',64)
    spec = Radio(taps=taps, floor=recipe.get('floor',.001), precoder=Precoders(**recipe.get('precoder',{})))
    if not (isinstance(taps,int) and 0 <= taps <= 256 and 0 < spec.floor <= 1):
        raise ValueError('Invalid prediction parameters')
    response = recipe.get('response')
    rounds = recipe.get('rounds', 1 if response else 0)
    choices = recipe.get('choices',list(range(9)))
    tol = recipe.get('tolerance',0.)
    if (not isinstance(rounds,int) or rounds < 0 or bool(rounds) != bool(response)
            or not 1 <= len(set(choices)) == len(choices)
            or any(not isinstance(i,int) or i not in range(9) for i in choices) or not np.isfinite(tol) or tol < 0):
        raise ValueError('Invalid search options')
    fixed = start in BASELINES + FIXED and response in (None, 'analytic')
    arms = []
    for seed in ([0] if fixed else seeds):
        actor = resolve_actor(start,seed)
        search = resolve_response(response,seed) if response else None
        arms.append(dict(name=name, radio=asdict(spec), seed=seed, actor=actor, response=search,
                         rounds=rounds, choices=choices, tolerance=tol))
    return arms


@lru_cache(maxsize=12)
def utility(path, sha):
    return Utility(ROOT/path, sha)


def actor_for(actor):
    if 'path' not in actor:
        return lambda core: rule(core, actor['name'])
    if actor['name'].startswith('student/'):
        from scripts.wcl_student import Student
        return Student(ROOT/actor['path'],actor['sha256'])
    import torch
    from scripts.motion_model import policy
    torch.set_num_threads(1)
    return policy(dict(actor, path=ROOT/actor['path']))


class Controller:
    """Each rollout gets a new report history and an independent recurrent state."""

    def __init__(self, arm):
        self.initial = actor_for(arm['actor'])
        self.arm = arm
        self.estimator = ReportSpeed()
        resp = arm['response']
        if not resp:
            self.model = None
        elif resp['name'] == 'analytic':
            self.model = lambda state, action: state.features(action, analytic=True)
        else:
            self.model = utility(resp['path'], resp['sha256'])

    def __call__(self, c):
        a = self.initial(c)
        if self.model is None:
            return a
        obs = context(c, self.estimator)
        state = State(obs, self.arm['response'].get('taps', self.arm['radio']['taps'] or 1))
        return improve(state, a, self.model, self.arm['rounds'], self.arm['choices'], self.arm['tolerance'])
