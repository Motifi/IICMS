"""The lock cannot be created by relabeling a weaker control."""
from copy import deepcopy
import unittest

from scripts.wcl_confirm import check_design
from scripts.wcl_eval import expand_trials
from scripts.wcl_latency import timing


def design():
    primary = ['prior','greedy','predict']
    recipes = [dict(name=n,start=k,taps=taps,precoder=dict(spatial='reference',allocation='equal'))
               for n,k,taps in zip(primary,('st','greedy','pair-st'),(0,0,192))]
    recipes.append(dict(name='proposal',start='greedy'))
    return dict(selected='proposal',primary=primary,recipes=recipes,stress=dict(
        contrasts=primary.copy(),recipes=deepcopy(recipes),speeds=[12,24],profile='mixed96',panel='stress'),
        offset=dict(contrasts=primary.copy(),recipes=deepcopy(recipes),speeds=[15,29],
                    profile='offset-plus',panel='main'))


class Freeze(unittest.TestCase):
    def test_no_relabeling_or_cross_panel_substitution(self):
        check_design(design())
        for key,value in [('taps',64),('start','mlp'),('precoder',{}),('response','fit'),
                          ('floor',.1),('predictor','individual'),('suppress_cb',True)]:
            bad = design()
            bad['recipes'][2][key]=value
            bad['stress']['recipes'][2][key]=value
            with self.assertRaises(ValueError):
                check_design(bad)
        bad = design()
        bad['stress']['recipes'][-1]['start']='CB_L2'
        with self.assertRaises(ValueError):
            check_design(bad)
        bad = design()
        bad['primary'][1]='prior'
        with self.assertRaises(ValueError):
            check_design(bad)

    def test_offset_registration_is_separate_and_fixed(self):
        for k,value in [('speeds',[15,30]),('profile','base'),('panel','stress')]:
            bad = design()
            bad['offset'][k] = value
            with self.assertRaises(ValueError):
                check_design(bad)
        bad = design()
        del bad['offset']
        with self.assertRaises(ValueError):
            check_design(bad)

    def test_profiles_and_timing(self):
        with self.assertRaises(ValueError):
            list(expand_trials([dict(name='x',start='NC',predictor='group',taps=0)],[827],'mixed96'))
        with self.assertRaises(ValueError):
            list(expand_trials([dict(name='x',start='NC')],[827],'unregistered'))
        self.assertEqual(timing([1.,2.,12.])['over_10ms'],1./3)
        with self.assertRaises(ValueError):
            timing([-1.,2.])
