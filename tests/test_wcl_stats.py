"""Synthetic crossed panels with analytically known paired contrasts."""
from copy import deepcopy
import unittest

import numpy as np

from scripts.wcl_stats import METRICS, accounting, panel, bootstrap, compare, retention, robustness, sign_tail, validation
from scripts.wcl_stats import FACTORIAL, factorial, factorial_effects, matched_history


def balanced():
    seeds = [11,22,33]
    speeds = [3,15,30]
    offsets = dict(new=9,prior=2,greedy=4,pred=8,hard=11)
    arms = [dict(name=n,seed=s) for n in offsets for s in ([0] if n=='greedy' else seeds)]
    config = dict(recipes=[dict(name=n) for n in offsets],train_seeds=seeds,
                  layouts=[1,2,3,4],speeds=speeds,arms=arms)
    rows = []
    for arm in arms:
        for layout in config['layouts']:
            for v in speeds:
                offset = offsets[arm['name']]
                val = 90+layout*2+arm['seed']/11-v+offset
                rows.append({k:.25 for k in METRICS} | dict(layout=layout,speed=v,mbps=val,**arm))
    return config,rows


class PairedStatistics(unittest.TestCase):
    def setUp(self):
        self.cfg,self.rows = balanced()
        self.data = panel(self.cfg,self.rows[::-1])
        self.r = self.data['mbps']
        self.speeds = self.cfg['speeds']
        self.primary = ['prior','greedy','pred']

    def test_balanced_unique_axes_and_rows(self):
        self.assertEqual(self.r['new'].shape,(3,3,4))
        self.assertEqual(self.r['greedy'].shape,(3,1,4))
        for rows in (self.rows[:-1],self.rows+[self.rows[0]],[dict(self.rows[0],mbps=np.nan)]+self.rows[1:]):
            with self.assertRaises(ValueError):
                panel(self.cfg,rows)
        bad = deepcopy(self.cfg)
        bad['arms'].pop()
        with self.assertRaises(ValueError):
            panel(bad,self.rows)

    def test_crossed_resampling_preserves_shared_effects(self):
        draws = bootstrap(self.r,5000,40)
        np.testing.assert_allclose(draws['new']-draws['prior'],7.)
        np.testing.assert_allclose(draws['new'][0]-draws['new'][-1],27.)
        self.assertGreater((draws['new']-draws['greedy']).std(),0.)
        b = bootstrap(self.r,5000,40,independent=True)
        self.assertGreater((b['new']-b['prior']).std(),0.)
        np.testing.assert_array_equal(draws['greedy'],b['greedy'])

    def test_simultaneous_bounds_and_descriptive_comparisons(self):
        result = compare(self.data,self.speeds,'new',self.primary,5000,40)
        estimates = {(x['control'],x['speed']):x for x in result['contrasts']}
        for k in self.speeds+['mean']:
            self.assertAlmostEqual(estimates['prior',k]['primary_lcb'],7.)
            self.assertEqual(estimates['pred',k]['wins'],4)
            self.assertAlmostEqual(estimates['pred',k]['delta_mbps'],1.)
            self.assertEqual(estimates['hard',k]['wins'],0)
            self.assertIsNone(estimates['hard',k]['primary_lcb'])
            self.assertAlmostEqual(estimates['hard',k]['all_controls_lcb'],-2.)
        fixed = estimates['greedy','mean']
        self.assertAlmostEqual(fixed['delta_mbps'],7.)
        self.assertLessEqual(fixed['all_controls_lcb'],fixed['primary_lcb'])
        self.assertLessEqual(estimates['greedy',3]['primary_lcb'],fixed['primary_lcb'])

    def test_retention_denominator_and_integral(self):
        x = np.array([[100,400],[80,300],[50,100]])
        end,area = retention(x,self.speeds)
        np.testing.assert_allclose(end,[50,25])
        np.testing.assert_allclose(area,[(12*90+15*65)/27,(12*87.5+15*50)/27])
        self.assertEqual(retention(x.mean(1),self.speeds)[0],30.)

    def test_resource_ratios_pool_bits_before_division(self):
        data = {k:{'one':np.array(v,dtype=float)[:,None,None]} for k,v in
                dict(mbps=[10,50],copies=[30,50],data=[40,60],dl_ctl=[5,15],air=[20,100]).items()}
        rows = accounting(data,[3,30],200,72)
        self.assertEqual(rows[-1]['speed'],'mean')
        self.assertEqual(rows[-1]['delivery_to_air_pct'],50.)
        self.assertEqual(rows[-1]['delivered_copies_per_bit'],4/3)
        self.assertEqual(rows[-1]['served_payload_per_bit'],5/3)
        self.assertEqual(rows[-1]['downlink_per_bit_lo'],2.)

    def test_radio_interaction_and_order_average_close_under_resampling(self):
        reference = dict(precoder=dict(spatial='reference',allocation='equal'))
        full = dict(precoder=dict(spatial='full'),suppress_cb=True)
        labels = [dict(name=n,start='greedy' if k<4 else 'student/demo/graph',
                       **(reference if k<2 else full),
                       **(dict(taps=0) if k in (0,2) else dict(predictor='calibrated')))
                  for k,n in enumerate(FACTORIAL)]
        cfg = dict(speeds=[3,15,30],recipes=labels)
        offset = np.arange(12).reshape(3,1,4)
        x = {n:offset+v for n,v in zip(FACTORIAL,[100.,120.,115.,146.,149.])}
        x['graph'] = x['graph']+np.array([-1.,0.,1.])[None,:,None]
        r = factorial_effects(bootstrap(x,300,10))
        np.testing.assert_allclose(r['pilot_average']+r['radio_average']+r['controller'],r['combined'])
        np.testing.assert_allclose(r['interaction'],11.)
        out = factorial(cfg,{k:x for k in METRICS},300,10)
        avg = {row['contrast']:row for row in out if row['metric']=='mbps' and row['speed']=='mean'}
        self.assertEqual(avg['pilot_average']['delta'],25.5)
        self.assertEqual(avg['radio_average']['delta_lo'],20.5)
        self.assertEqual(avg['controller']['delta'],3.)
        self.assertGreater(avg['controller']['delta_hi'],3.)
        for i in range(5):
            bad = deepcopy(cfg)
            bad['recipes'][i]['taps'] = 192
            with self.assertRaises(ValueError):
                factorial(bad,{k:x for k in METRICS},300,10)

    def test_same_filter_graph_policy_contrasts(self):
        labels = ['graph','graph-long','st-adapt','st-long']
        starts = ['student/demo/graph','adapt/demo/st']
        cfg = dict(recipes=[dict(name=n,start=starts[i//2],taps=192 if i%2 else 64)
                            for i,n in enumerate(labels)],speeds=self.speeds)
        rates = {k:self.r['new']+v for k,v in zip(labels,[3.,9.,0.,4.])}
        result = matched_history(cfg,rates,300,44)
        x = {r['contrast']:r for r in result if r['speed']=='mean'}
        self.assertAlmostEqual(x['controller_192']['delta_mbps_lo'],5.)
        self.assertAlmostEqual(x['controller_64']['delta_mbps_hi'],3.)
        self.assertAlmostEqual(x['interaction']['delta_mbps'],2.)
        cfg['recipes'][1]['inertia']=2.
        with self.assertRaises(ValueError):
            matched_history(cfg,rates,300,44)

    def test_extreme_seeds_leave_one_out_and_ties(self):
        self.assertEqual(sign_tail(np.zeros(3)),1.)
        self.assertEqual(sign_tail(np.array([2.,-1.,0.,1.])),.5)
        result = robustness(np.array([[3.,6.,3.],[5.,10.,3.]]),np.array([[3.,4.,2.]]))
        self.assertEqual(result['worst_seed_pair_mbps'],1.)
        self.assertEqual(result['min_leave_one_layout_mbps'],1.)
        self.assertEqual(result['sign_p'],.125)
        r = compare(self.data,self.speeds,'new',self.primary,5000,40)
        d = next(x for x in r['contrasts'] if x['speed']=='mean' and x['control']=='pred')
        self.assertEqual(d['worst_seed_pair_mbps'],-1.)
        self.assertEqual(d['min_leave_one_layout_mbps'],1.)
        self.assertEqual(d['sign_p'],1/16)

    def test_gate_rejects_a_loss_at_one_speed_or_bad_retention(self):
        gate = lambda: validation(self.data,self.speeds,'new',self.primary)['passed']
        self.assertTrue(gate())
        self.r['new'][-1] -= 8.
        self.assertFalse(gate())
        self.r['new'][-1] += 8.
        self.r['new'][0] += 100.
        self.assertFalse(gate())
