"""Out-of-distribution checks for heterogeneous mobility and Doppler spectra.

This extension does not expose velocities to the controller. A received vector
of quantized displacement estimates enables a different temporal filter for
each UE, accounting for the Doppler spectra of its co-pilot users.
"""
from collections import deque
from functools import lru_cache
import hashlib
import numpy as np

from scripts.wcl_predict import Forecast, NOISE_FRACTIONS, filters, isotropic
from utils.channel_api import DopplerFading


def mixed_motion(sim, layout, speed, spread=.25, waves=96):
    """Change both RWP motion and physical Doppler, before the first radio block."""
    if (sim.t != 0 or sim.radio.time != 0 or speed<=0 or not 0<=spread<1 or waves<2
            or np.any(sim.c._speed != speed)):
        raise ValueError('Expected a fresh mobile trajectory')
    rng = np.random.default_rng([layout,261215])
    c,r = sim.c,sim.radio
    scale = rng.permutation(np.linspace(1.-spread,1.+spread,c.agent_num))
    c._speed = c._speed*scale
    c._velocity *= scale[:,None]
    r.fading = DopplerFading(rng,(c.agent_num,c.ap_num,c.antennas_per_ap),c._speed,c.carrier_ghz,waves)
    start = hashlib.sha256()
    for x in (c.aps_xy,r.fading.coefficients,c.backhaul_caps,c.users_xy,c.mu,c._waypoints,c._rate_req_mbps,scale):
        start.update(x.tobytes())
    sim.first = start.copy()
    sim.geo = start
    sim.geo.update(r.fading.frequency.tobytes())


class IndividualSpeeds:
    """A waypoint turn shortens a displacement. Use the median of five reports."""

    def __init__(self):
        self.last = None
        self.recent = deque(maxlen=5)

    def __call__(self,report):
        if self.last is not None:
            previous,xy = self.last
            dt = report.measured_at-previous
            if dt < 0:
                raise ValueError('Out of order mobility reports')
            if dt>0:
                self.recent.append(np.linalg.norm(report.xy-xy,axis=1)/dt)
        self.last = report.measured_at,report.xy.copy()
        if not self.recent:
            return None
        return tuple(np.clip(np.rint(4*np.median(self.recent,axis=0)),0,255)*.25)


@lru_cache(maxsize=512)
def spectrum(v,carrier,block,delay,n):
    return (isotropic(v,carrier,block*np.arange(n)),
            isotropic(v,carrier,delay+block*np.arange(n)))


def group_filters(beta,noise,speeds,history,n):
    """Solve one system for all UEs reusing a pilot at an AP.

    Columns of H are shifted covariance vectors for each co-pilot UE.
    For standardized observations C is the sum of their normalized Toeplitz
    matrices plus the pilot noise fraction. Weak diagonal loading only
    regularizes very high SNR. Coefficients are local to each AP.
    """
    p = history.pilots
    users,a = beta.shape
    if users%p or users!=len(speeds) or not 1<=n<=history.taps or noise<=0:
        raise ValueError('Invalid pilot mixture')
    table = [spectrum(v,history.carrier,history.block,history.delay,n) for v in speeds]
    corr,shifted = (np.stack(x).reshape(-1,p,n) for x in zip(*table))
    slow = beta.reshape(-1,p,a)
    variance = slow.sum(0)+noise
    frac = noise/variance
    norm = np.minimum(1., (1.-history.floor)/np.maximum(1.-frac,1e-30))
    col = np.einsum('jpa,jpt->pat', slow/variance*norm,corr)
    col[...,0] = 1.
    t = np.arange(n)
    covariance = col[:,:,np.abs(t[:,None]-t)]
    h = np.broadcast_to(shifted.transpose(1,2,0)[:,None],(p,a,n,users//p))
    solution = np.linalg.solve(covariance,h)
    reduction = np.einsum('patj,patj->jpa',h,solution)
    return solution.transpose(0,1,3,2).astype('f'),reduction


class GroupForecast(Forecast):
    """Refresh AP-local coefficients at most once per 100 ms after startup."""

    def __init__(self,radio,carrier,taps,floor=.001,*,mode='group'):
        super().__init__(radio,carrier,taps,floor)
        if mode not in ('group','individual','individual-exact','adaptive'):
            raise ValueError('Unknown per-user pilot solver')
        self.last_fit = None
        self.current = None
        self.speeds = None
        self.mode = mode
        self.user_count = len(radio.fading.doppler)

    def announce(self,radio,speed):
        if speed is None:
            return
        if (self.speed_update is not None or len(speed)!=self.user_count or
                not all(0<=v<=63.75 and v*4==int(v*4) for v in speed)):
            raise ValueError('Invalid speed vector')
        # Robust dispersion from arrived per-UE estimates. When the central
        # 80% agree to one code, encode a shared scalar and use the cached
        # common filter. The header specifies the length of the message.
        octets = len(speed)
        if self.mode=='adaptive':
            lo,hi = np.percentile(speed,[10,90])
            if hi-lo<=.25:
                shared = float(.25*np.rint(4*np.median(speed)))
                speed = (shared,)*len(speed)
                octets = 1
        if self.speeds == speed:
            return
        bits = np.full_like(radio.capacity,8*(16+octets))
        sent = radio.downlink.send(bits,radio.time,radio.time+radio.step_s-radio.latency-radio.processing,
                                   'coordination')
        if not np.isfinite(sent).all():
            raise ValueError('Speed vector did not fit')
        self.speed_update = (sent.max()+radio.latency+radio.processing,speed)
        self.side_bits += int(bits.sum())

    def observe(self,time,pilots,beta,noise):
        if self.speed_update is not None and self.speed_update[0]<=time+1e-12:
            self.speeds = self.speed_update[1]
            self.predictor.speed = (self.speeds[0] if self.mode=='adaptive' and
                                    len(set(self.speeds))==1 else None)
            self.speed_update = self.current = self.last_fit = None
            self.correlations.clear()
        buf = self.predictor
        if self.speeds is None or buf.speed is not None:
            return buf.predict(pilots,beta,noise)
        b,users,a = beta.shape
        p = buf.pilots
        if users!=self.user_count or users%p or pilots.shape != (b,*buf.history.shape[1:]):
            raise ValueError('Unaligned pilot observations')
        std = np.sqrt(beta.reshape(b,-1,p,a).sum(1)+noise)
        z = (pilots/std[...,None]).astype(np.complex64)
        estimates = np.empty((*beta.shape,buf.history.shape[-1]),dtype=np.complex64)
        errors = np.empty_like(beta)
        for i in range(b):
            buf.count = min(buf.taps,buf.count+1)
            buf.start = (buf.start-1)%buf.taps
            buf.history[buf.start] = buf.history[buf.start+buf.taps] = z[i]
            n = buf.taps if buf.count==buf.taps else 1 << (buf.count.bit_length()-1)
            now = time+i*buf.block
            if self.current is None or self.current[0].shape[-1]!=n or now-self.last_fit>=.1-1e-10:
                solver = {'individual':individual_filters,
                          'individual-exact':individual_exact_filters}.get(self.mode,group_filters)
                self.current = solver(beta[i],noise,self.speeds,buf,n)
                self.last_fit = now
            weight,gain = self.current
            signal = np.einsum('pajt,tpan->jpan',weight,buf.history[buf.start:buf.start+n])
            scale = (beta[i].reshape(-1,p,a)/std[i]).reshape(users,a)
            estimates[i] = signal.reshape(users,a,-1)*scale[...,None]
            errors[i] = np.maximum(0.,beta[i]-scale**2*gain.reshape(users,a))
        return estimates,errors

    def extrapolate(self,estimate,error,beta_pilot,age):
        if self.predictor.speed is not None:
            return super().extrapolate(estimate,error,beta_pilot,age)
        dt = age-self.predictor.delay
        if dt < -1e-9:
            raise ValueError('Future prediction')
        if self.speeds is None or abs(dt)<1e-9:
            return estimate,error
        lag = round(dt/self.predictor.block)
        if lag not in self.correlations:
            self.correlations[lag] = np.array([float(isotropic(v,self.predictor.carrier,
                  lag*self.predictor.block)) for v in self.speeds])[:,None]
        r = self.correlations[lag]
        return estimate*r[...,None], error*r**2+beta_pilot*(1.-r**2)


def individual_filters(beta,noise,speeds,history,n):
    """Control with user speeds but no co-pilot spectral mixture.

    A user-specific Wiener filter approximates the whole group's spectrum
    by that of the desired user. As for common-speed filtering, local pilot
    noise fractions index ten precomputed filters per velocity.
    """
    p = history.pilots
    variance = beta.reshape(-1,p,beta.shape[1]).sum(0)+noise
    bins = np.searchsorted(.5*(NOISE_FRACTIONS[1:]+NOISE_FRACTIONS[:-1]),noise/variance)
    weights,gain = [],[]
    for k,v in enumerate(speeds):
        w,q = filters(v,history.carrier,history.block,history.delay,n,history.floor)
        weights.append(w[bins[k%p]])
        gain.append(q[bins[k%p]])
    return (np.stack(weights).reshape(-1,*bins.shape,n).transpose(1,2,0,3),
            np.stack(gain).reshape(-1,*bins.shape))


@lru_cache(maxsize=256)
def eigenbasis(v,carrier,block,delay,n):
    corr,r = spectrum(v,carrier,block,delay,n)
    lag = np.arange(n)
    vals,vecs = np.linalg.eigh(corr[np.abs(lag[:,None]-lag)])
    return vals,vecs,vecs.T@r


def individual_exact_filters(beta,noise,speeds,history,n):
    """Unbinned user-specific reference with the same loading as the mixture."""
    p = history.pilots
    variance = beta.reshape(-1,p,beta.shape[1]).sum(0)+noise
    f = np.maximum(noise/variance,history.floor)
    weights,gain = [],[]
    for k,v in enumerate(speeds):
        vals,vecs,projected = eigenbasis(v,history.carrier,history.block,history.delay,n)
        fraction = f[k%p,:,None]
        y = projected/((1.-fraction)*vals+fraction)
        weights.append(y@vecs.T)
        gain.append(y@projected)
    return (np.stack(weights).reshape(-1,*f.shape,n).transpose(1,2,0,3).astype('f'),
            np.stack(gain).reshape(-1,*f.shape))


def configure(sim,layout,speed,profile,predictor):
    """Fixed experimental variants, identically applied to every registered arm."""
    if profile=='mixed96':
        mixed_motion(sim,layout,speed)
    elif profile=='dense96':
        mixed_motion(sim,layout,speed,spread=0.)
    elif profile in ('offset-plus','offset-minus'):
        from scripts.wcl_calibration import doppler_offset
        doppler_offset(sim,speed,1. if profile=='offset-plus' else -1.)
    elif profile=='offset-grid':
        from scripts.wcl_calibration import doppler_offset
        from scripts.wcl_sensitivity import bandwidth_error
        mixed_motion(sim,layout,speed,spread=0.)
        doppler_offset(sim,speed,bandwidth_error(layout))
    elif profile!='base':
        raise ValueError('Unknown mobility profile')
    if predictor in ('calibrated','no-peer-variance'):
        from scripts.wcl_calibration import CalibratedForecast
        sim.speed = IndividualSpeeds()
        sim.radio.forecast = CalibratedForecast(sim.radio,sim.c.carrier_ghz,sim.spec.taps,sim.spec.floor)
        if predictor=='no-peer-variance':
            from scripts.wcl_sensitivity import NoPeerVariance
            if sim.spec.precoder.spatial not in ('priced','full'):
                raise ValueError('Expected priced directions')
            sim.radio.beam_policy = NoPeerVariance(sim.spec.precoder)
    elif predictor=='upper':
        from scripts.wcl_sensitivity import UpperSpeed
        sim.speed = UpperSpeed()
    elif predictor in ('group','individual','individual-exact','adaptive'):
        if not sim.spec.taps:
            raise ValueError('A group predictor requires a positive tap count')
        sim.speed = IndividualSpeeds()
        sim.radio.forecast = GroupForecast(sim.radio,sim.c.carrier_ghz,sim.spec.taps,sim.spec.floor,
                                           mode=predictor)
    elif predictor!='common':
        raise ValueError('Unknown predictor')
