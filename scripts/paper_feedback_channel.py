"""Conditional second moment from arrived leakage of a single NC transmit beam."""
import numpy as np


def nc_projection_scale(report,previous_gain,antennas,step_seconds,keep,states):
    gain=report.gain
    scale=np.ones_like(gain)
    metrics=report.metrics
    if previous_gain is None or not metrics:
        return scale
    serving=metrics["served_by_ap"]
    nc=metrics["applied_mode"]==2
    singleton=(serving.sum(0)==1)&(serving[nc].sum(0)==1)
    eligible=singleton[None,:]&~serving&(metrics["ap_power"][None,:]>0)
    # beta at the previous transmission is reconstructible once both reports arrive.
    weight=metrics["csi_age_ms"][:,None]/(1000*step_seconds)
    tx_gain=previous_gain*(gain/previous_gain)**weight
    projected=np.divide(metrics["ap_interference"],tx_gain*metrics["ap_power"][None,:],
                        out=np.ones_like(gain),where=eligible)
    persistence=keep+(1-keep)/states
    # For an independent isotropic unit beam and normalized Gaussian channel,
    # E[||h||^2 | one observed projection power x] = x + antennas - 1.
    moment=1+persistence*metrics["rho2"][:,None]*(projected-1)/antennas
    scale[eligible]=np.sqrt(moment[eligible])
    return scale


def apply_scale(estimate,actual,scale,rho2):
    correction=(scale[None,:,:,None]-1)*estimate
    return estimate+correction,actual+np.sqrt(rho2)[None,:,None,None]*correction


def condition_on_previous_pilot(estimate,actual,past_at_current_gain,retained,rho2,*,norm_only):
    """Offline information diagnostic with a previous AP-local pilot, outside the slow report."""
    if norm_only:
        norm=np.linalg.norm(estimate,axis=-1,keepdims=True)
        direction=np.divide(estimate,norm,out=np.zeros_like(estimate),where=norm>0)
        replacement=direction*np.linalg.norm(past_at_current_gain,axis=-1,keepdims=True)
    else:
        replacement=past_at_current_gain
    change=np.where(retained[...,None],replacement-estimate,0)
    return estimate+change,actual+np.sqrt(rho2)[None,:,None,None]*change
