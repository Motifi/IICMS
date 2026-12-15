"""Local Doppler bandwidth checks based solely on received pilot prefixes."""
from functools import lru_cache

import numpy as np

from scripts.wcl_predict import NOISE_FRACTIONS, PilotHistory, filters
from scripts.wcl_heterogeneous import GroupForecast


@lru_cache(maxsize=64)
def candidates(speed, carrier, block, floor):
    offsets = np.arange(-4,5)*.25
    grid = np.clip(speed+offsets,0.,63.75)
    bank = np.stack([filters(float(v),carrier,block,block,32,floor)[0] for v in grid],axis=-1)
    return grid,bank.astype(np.complex64)


def calibration_loss(history, fraction, bank):
    """Eight one-step errors for each local pilot and antenna, summed by AP.

    The newest-first prefix uses samples 1..32 to forecast sample 0, then
    2..33 for sample 1 and so on. Sample 0 is already a *received* pilot.
    Its standardized autocovariance at positive lags includes (1-f).
    """
    if history.shape[0]!=40 or history.shape[1:3]!=fraction.shape or bank.shape[1:]!=(32,9):
        raise ValueError('Unaligned calibration window')
    _,p,a,m = history.shape
    bins = np.searchsorted(.5*(NOISE_FRACTIONS[1:]+NOISE_FRACTIONS[:-1]),fraction)
    windows = np.lib.stride_tricks.sliding_window_view(history[1:],32,axis=0)
    x = windows.transpose(1,2,0,3,4).reshape(p,a,8*m,32)
    y = history[:8].transpose(1,2,0,3).reshape(p,a,8*m,1)
    weight = (1.-fraction).astype(np.float32)
    residual = (x @ bank[bins])*weight[...,None,None]-y
    return ((np.abs(residual)**2).sum(2)*weight[...,None]).sum(0)


class CalibratedHistory(PilotHistory):
    """Check a scalar displacement estimate every 40 received pilots.

    Calibration is local. Its result is never signaled to peer APs, and
    does not overwrite the recorded displacement estimate.
    """

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.taps<40:
            raise ValueError('Calibration needs a history of at least 40 pilots')
        self.fitted_speed = self.correction = None
        self.until_check = 0

    def calibrate(self,fraction):
        grid,bank = candidates(self.speed,self.carrier,self.block,self.floor)
        loss = calibration_loss(self.history[self.start:self.start+40],fraction,bank)
        index = np.where(loss.min(1)<.97*loss[:,4],loss.argmin(1),4)
        self.correction = None if np.all(index==4) else grid[index]
        self.until_check = 40
        self.fitted_speed = self.speed

    def predict(self,pilots,beta,noise):
        if self.speed is None:
            self.until_check = 0
            return super().predict(pilots,beta,noise)
        b,users,aps = beta.shape
        if users%self.pilots or pilots.shape != (b,*self.history.shape[1:]):
            raise ValueError('Unaligned observations')
        if self.fitted_speed!=self.speed:
            self.until_check = 0
            self.correction = None
        if self.count>=40 and self.until_check<=0:
            var = beta[0].reshape(-1,self.pilots,aps).sum(0)+noise
            self.calibrate(noise/var)
        # A split makes timing independent of how received pilots are batched.
        span = 40-self.count if self.count<40 else self.until_check
        if b>span:
            first = self.predict(pilots[:span],beta[:span],noise)
            rest = self.predict(pilots[span:],beta[span:],noise)
            return tuple(np.concatenate(pair) for pair in zip(first,rest))
        self.until_check -= b
        if self.correction is None:
            return super().predict(pilots,beta,noise)
        return self.corrected(pilots,beta,noise)

    def corrected(self,pilots,beta,noise):
        b,users,a = beta.shape
        groups = np.arange(users)%self.pilots
        variance = beta.reshape(b,-1,self.pilots,a).sum(1)+noise
        std = np.sqrt(variance)
        z = (pilots/std[...,None]).astype(np.complex64)
        bins = np.searchsorted(.5*(NOISE_FRACTIONS[1:]+NOISE_FRACTIONS[:-1]),noise/variance)
        pred = np.empty_like(z)
        reduction = np.empty_like(variance)
        grid,index = np.unique(self.correction,return_inverse=True)
        last_n = None
        for i in range(b):
            self.count = min(self.taps,self.count+1)
            self.start = (self.start-1)%self.taps
            self.history[self.start] = self.history[self.start+self.taps] = z[i]
            n = self.taps if self.count==self.taps else 1 << (self.count.bit_length()-1)
            if n!=last_n:
                bank,gain = (np.stack(x) for x in zip(*(filters(float(v),self.carrier,self.block,
                    self.delay,n,self.floor) for v in grid)))
                last_n = n
            pred[i] = np.einsum('pat,tpan->pan',bank[index,bins[i]],self.history[self.start:self.start+n])
            reduction[i] = gain[index,bins[i]]
        scale = beta/std[:,groups]
        estimate = (scale[...,None]*pred[:,groups]).astype(np.complex64)
        return estimate,np.maximum(beta-scale**2*reduction[:,groups],0.)


class CalibratedForecast(GroupForecast):
    """Use joint spectra for mixed users and pilot validation for a common speed."""

    def __init__(self,radio,carrier,taps,floor=.001):
        super().__init__(radio,carrier,taps,floor,mode='adaptive')
        self.predictor = CalibratedHistory(radio.parameters.pilot_symbols,radio.antennas,
            len(radio.capacity),radio.block_s,.5*radio.data_s,carrier,taps,floor)

    def observe(self,time,pilots,beta,noise):
        if self.speed_update is not None and self.speed_update[0]<=time+1e-12:
            self.predictor.until_check = 0
        return super().observe(time,pilots,beta,noise)


def doppler_offset(sim,speed,offset):
    """Change only the propagation spectrum. Motion reports retain the RWP speed."""
    if sim.t!=0 or sim.radio.time!=0 or speed<=0 or speed+offset<0 or np.any(sim.c._speed!=speed):
        raise ValueError('Expected a fresh homogeneous mobile trajectory')
    fading = sim.radio.fading
    fading.frequency *= (speed+offset)/speed
    fading.doppler *= (speed+offset)/speed
    sim.geo.update(fading.frequency.tobytes())
