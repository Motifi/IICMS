"""A switching cost in the logits of a restricted all-user leakage policy."""
import numpy as np

from scripts.wcl_data import context
from scripts.wcl_policy import Controller
from scripts.wcl_student import inputs
from scripts.wcl_value import State


def stable_choice(logits,choices,previous,bonus):
    """Max over equivalent labels, then charge a mode or size switch once.

    Maximizing the score of each equivalence class preserves the original
    deterministic mode when bonus is zero, including the original tie-break.
    """
    if not np.isfinite(bonus) or bonus<0 or logits.ndim!=2 or logits.shape[1]!=len(choices):
        raise ValueError('Invalid switch penalty or action scores')
    executed = np.where(choices>=4,8,choices)
    if previous is not None:
        if previous.shape!=(len(logits),):
            raise ValueError('Misaligned action history')
        logits = logits+bonus*(previous[:,None]==executed)
    return executed[logits.argmax(1)]


def validate(recipe):
    if 'inertia' not in recipe:
        return
    penalty = recipe['inertia']
    if (not isinstance(penalty,(int,float)) or isinstance(penalty,bool) or
            not np.isfinite(penalty) or penalty<0 or not recipe['start'].startswith('student/')
            or not recipe.get('suppress_cb') or recipe.get('response')):
        raise ValueError('Logit inertia requires a direct student with redundant CB removed')


class StableStudent:
    def __init__(self,student,bonus):
        self.student = student
        self.previous = None
        self.bonus = bonus

    def __call__(self,core):
        actor = self.student
        state = State(context(core,actor.estimator),int(actor.params['taps']))
        x,idx = inputs(state)
        action = stable_choice(actor.logits(x[0],idx[0]),actor.params['choices'],self.previous,self.bonus)
        self.previous = action.copy()
        return action


def controller(arm):
    base = Controller(arm)
    if arm.get('inertia',0.)==0.:
        return base
    if arm['response'] is not None or not arm['suppress_cb'] or not arm['actor']['name'].startswith('student/'):
        raise ValueError('Unsupported postprocessing')
    return StableStudent(base.initial,arm['inertia'])
