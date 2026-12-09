import unittest
import numpy as np
from scripts.probe_causal_score_regression import fit,fold_costs


class GroupedRidgeTests(unittest.TestCase):
    def test_sufficient_statistics_match_separate_fits(self):
        rng=np.random.default_rng(128)
        x=rng.normal(size=(5,21,12))
        x[:,:,1]=1
        x[:,:,2]=x[:,:,3]
        y=rng.normal(size=(5,21,9))
        grid=(.03,.3,3.)
        costs=fold_costs(x,y,grid)
        for alpha in grid:
            errors=[]
            for j in range(5):
                keep=np.arange(5)!=j
                w,b=fit(x[keep].reshape(-1,12),y[keep].reshape(-1,9),alpha)
                action=(x[j]@w+b).argmax(-1)
                errors.append(-y[j,np.arange(21),action].mean())
            self.assertAlmostEqual(costs[alpha],np.mean(errors),places=12)
