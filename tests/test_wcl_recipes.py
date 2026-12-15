"""Validate the checked-in inference plans without loading private weights."""
from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.wcl_confirm import check_design, matrix
from scripts.wcl_eval import build, expand_trials
from scripts.wcl_policy import read


CONFIG = Path(__file__).resolve().parents[1] / 'configs'


def recipes(name):
    return read(CONFIG/f'wcl_{name}.json')


def keyed(rows):
    return {r['name']:r for r in rows}


class Recipes(unittest.TestCase):
    def test_design_has_only_validated_main_arms(self):
        plan = recipes('design')
        check_design(plan)
        validation = keyed(recipes('validation'))
        for row in plan['recipes']:
            self.assertEqual(row,validation[row['name']])
        for group in ('demo','timing','long_timing'):
            for row in recipes(group):
                if row['name']!='teacher':
                    self.assertEqual(row,validation[row['name']])
        self.assertEqual(set(keyed(recipes('demo'))), {'graph','greedy','matched-greedy'})

    def test_graph_and_dense_match_and_controls_pay_for_the_same_radio(self):
        items = keyed(recipes('validation'))
        graph = items['graph']
        self.assertTrue(graph['suppress_cb'])
        self.assertEqual(graph['precoder']['spatial'],'full')
        self.assertEqual(graph['predictor'],'calibrated')
        for key in ('dense','ordinary'):
            self.assertEqual(items[key],dict(graph,name=key,start=items[key]['start']))
        for key in ('st-adapt','mlp-adapt','matched-greedy'):
            common = {k:v for k,v in graph.items() if k!='inertia'}
            self.assertEqual(items[key],dict(common,name=key,start=items[key]['start']))
        self.assertEqual(items['st-predict'],dict(items['predict-192'],start='st',name='st-predict'))

    @patch('scripts.wcl_policy.resolve_actor',side_effect=lambda actor,seed:dict(name=actor))
    def test_disjoint_full_matrices(self,_):
        plan,stages = recipes('design'),recipes('stages')
        val = stages['validation']
        train = stages['training_seeds']
        cfg = build('validation',recipes('validation'),val['layouts'],val['speeds_mps'],train,val['steps'])
        panels = set(cfg['layouts'])
        for name,size in [('confirmation',20),('stress',10),('offset',10)]:
            run = matrix(plan,name)
            self.assertEqual(len(run['layouts']),size)
            self.assertTrue(panels.isdisjoint(run['layouts']))
            panels.update(run['layouts'])
            self.assertEqual(run['steps'],10000)
            self.assertEqual(run['execution'],'deterministic')
            for key in (plan['selected'],'matched-greedy'):
                ids = [x['seed'] for x in run['arms'] if x['name']==key]
                self.assertEqual(ids,[0] if key=='matched-greedy' else train)
        self.assertEqual(len(list(expand_trials(recipes('demo'),[827],'base'))),3)
