"""Additional development controls for non-grid Doppler mismatch and peer metadata."""
import numpy as np

from scripts.wcl_beams import PriceUpdate
from scripts.wcl_predict import ReportSpeed


# This layout-dependent quantity is used only in the propagation model.
# Each block of 12 layouts covers both signs. The permuted association
# prevents a monotonic trend with layout ID and is independent of outcomes.
OFFSETS = (.43,-.77,-.08,.93,-.58,.27,-.93,.08,.77,-.43,-.27,.58)


def bandwidth_error(layout):
    if not 31510000<=layout<31511000:
        raise ValueError('Development-only bandwidth sweep')
    return OFFSETS[(layout-31510060)%len(OFFSETS)]


def request(policy,core,arm):
    """Optional CB suppression when the beam already uses every local estimate.

    The action is transformed before the environment receives the request.
    Thus serialization, admissions, queues and the next observation reflect
    the executed action, including its possibly different activation time.
    """
    action = policy(core)
    if not arm.get('suppress_cb',False):
        return action
    if arm['radio']['precoder']['spatial'] not in ('full','local'):
        raise ValueError('Suppress CB only for an all-user leakage rule')
    return np.where((action>=4)&(action<8),8,action)


class UpperSpeed(ReportSpeed):
    """Conservative one-sided support expansion with the same octet budget."""

    def __call__(self,report):
        speed = super().__call__(report)
        return None if speed is None else min(speed+1.,63.75)


class NoPeerVariance(PriceUpdate):
    """Ablation when receivers do not share remote error statistics.

    Leave a site's own non-JT error unchanged. JT directions and branch
    powers can only use the exchanged quantized channel and the prices.
    """

    def compute(self,local,error,serving,protection,joint,power,noise):
        if joint:
            zeros = np.zeros_like(error)
            joint = {u:(h,zeros) for u,(h,_) in joint.items()}
        return super().compute(local,error,serving,protection,joint,power,noise)
