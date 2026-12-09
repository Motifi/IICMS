"""Small anti-regression tests for the actor-proposal candidate construction."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts import evaluate_paper_actor_proposals as proposals


class CandidateConstructionTests(unittest.TestCase):
    def setUp(self):
        self.scores = np.array([
            [0.0, 3.0, 1.0],
            [2.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ])
        self.uniforms = np.array([
            [0.10, 0.10, 0.10],
            [0.40, 0.40, 0.40],
            [0.70, 0.70, 0.70],
            [0.20, 0.80, 0.30],
            [0.90, 0.60, 0.50],
            [0.50, 0.20, 0.90],
        ])

    def test_same_candidates_same_scores(self):
        first = proposals.build_candidates(self.scores, self.uniforms, 0)
        second = proposals.build_candidates(self.scores, self.uniforms, 0)
        self.assertTrue(np.array_equal(first, second))
        self.assertEqual(first.shape, (8, 3))

        def scorer(profiles):
            return np.asarray(profiles, dtype=np.float64).sum(axis=1)

        scores_first = proposals.score_candidate_table(first, scorer)
        scores_second = proposals.score_candidate_table(second, scorer)
        self.assertTrue(np.array_equal(scores_first, scores_second))
        self.assertEqual(proposals.select_candidate(scores_first), proposals.select_candidate(scores_second))

    def test_degenerates_to_anchor(self):
        self.assertEqual(proposals.select_candidate(np.zeros(8), anchor_index=0), 0)
        tied = np.array([4.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(proposals.select_candidate(tied, anchor_index=0), 0)
        higher = np.array([0.0, 5.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(proposals.select_candidate(higher, anchor_index=0), 1)
        constant = np.zeros((3, 3))
        self.assertTrue(np.array_equal(proposals.argmax_with_anchor(constant, 0),
                                       np.zeros(3, dtype=np.int64)))
        tie = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
        self.assertTrue(np.array_equal(proposals.argmax_with_anchor(tie, 0), np.array([0, 1])))

    def test_independent_sampling(self):
        first = proposals.build_candidates(self.scores, self.uniforms, 0)
        repeated = proposals.build_candidates(self.scores, self.uniforms, 0)
        changed = proposals.build_candidates(self.scores, self.uniforms[::-1], 0)
        self.assertTrue(np.array_equal(first, repeated))
        self.assertFalse(np.array_equal(first[2:], changed[2:]))
        self.assertEqual(first[0].tolist(), [0, 0, 0])
        self.assertEqual(first[1].tolist(), [1, 0, 0])

        high = np.array([[50.0, -50.0, -50.0]])
        low_sample = proposals.softmax_sample(high, np.array([0.01]))
        high_sample = proposals.softmax_sample(high, np.array([0.99]))
        self.assertEqual(int(low_sample[0]), 0)
        self.assertEqual(int(high_sample[0]), 0)
        self.assertEqual(proposals.softmax_sample(high, np.array([0.01])).tolist(),
                         proposals.softmax_sample(high, np.array([0.01])).tolist())

    def test_anchor_is_always_the_first_candidate(self):
        candidates = proposals.build_candidates(self.scores, self.uniforms, 2)
        self.assertTrue(np.all(candidates[0] == 2))
        self.assertEqual(candidates.shape[0], proposals.CANDIDATE_COUNT)
        self.assertEqual(candidates.shape[0], 8)

    def test_batched_scores_match_independent_radio_replays(self):
        from envs.physical_downlink import Schedule
        from scripts.diagnose_paper_action_ceiling import replay
        rng = np.random.default_rng(175)
        core = SimpleNamespace(agent_num=3, _radio=SimpleNamespace(capacity=np.array([20,35,50])*1e6,
            power=1., noise=.2, bandwidth=20e6, params=SimpleNamespace(paper_xi=1.1)))
        candidates = rng.integers(0,3,(8,3))
        pairs = rng.normal(size=(2,8,3,3,2)) + 1j*rng.normal(size=(2,8,3,3,2))
        for order in (np.array([[0,1],[1,0],[2,1]]), np.array([[1,0],[1,2],[0,2]])):
            schedules = [Schedule.from_clusters([m]*3, order, 3) for m in range(3)]
            menu = tuple(np.stack([getattr(s,field) for s in schedules]) for field in ("mode","serving","protect"))
            scored = proposals.score_profiles(core,menu,candidates,*pairs,"cpu")
            independent = []
            for profile in candidates:
                schedule = Schedule.from_clusters(profile,order,3)
                independent.append(np.mean([replay(core,pair,schedule).sum() for pair in zip(*pairs)]))
            np.testing.assert_allclose(scored,independent,atol=1e-8,rtol=1e-10)


if __name__ == "__main__":
    unittest.main()
