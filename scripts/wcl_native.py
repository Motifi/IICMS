"""Optional CPU implementation of the three-user, four-antenna mixed pilot update.

The registered experiment uses scripts.wcl_heterogeneous and NumPy. Build
from the two local C sources in a new directory. No downloaded binary
or pre-existing library is loaded. This module is independent of training.
"""
import ctypes as ct
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np

from scripts.wcl_calibration import CalibratedForecast
from scripts.wcl_heterogeneous import spectrum


SOURCES = tuple(Path(__file__).resolve().parent/'native'/f'pilot_{k}.c' for k in ('solver','apply'))


def compile_kernels(directory):
    """Build a host-specific library with GCC. Use a private fresh directory."""
    compiler = shutil.which('gcc')
    if compiler is None:
        raise RuntimeError('The optional CPU benchmark needs GCC')
    out = Path(directory).resolve()
    out.mkdir(parents=True,exist_ok=False)
    flags = ['-std=c11','-O3','-march=native','-fno-math-errno','-Wall','-Wextra']
    if os.name!='nt':
        flags.append('-fPIC')
    library = out/('pilots.dll' if os.name=='nt' else 'pilots.so')
    objects = []
    for path in SOURCES:
        obj = out/(path.stem+'.o')
        # Preserve the reference complex64 accumulation order for the FIR.
        extra = ['-ffp-contract=off'] if path.stem=='pilot_apply' else []
        subprocess.run([compiler,*flags,*extra,'-c',str(path),'-o',str(obj)],check=True)
        objects.append(str(obj))
    subprocess.run([compiler,'-shared','-o',str(library),*objects],check=True)
    version = subprocess.check_output([compiler,'--version'],text=True).splitlines()[0]
    return library,version


class PilotKernels:
    """Solve all Toeplitz systems and filter one complex pilot per AP and group."""

    def __init__(self,directory):
        self.path,self.compiler = compile_kernels(directory)
        lib = ct.CDLL(str(self.path))
        def buffer(t):
            return np.ctypeslib.ndpointer(dtype=t,flags=['C_CONTIGUOUS','ALIGNED'])
        real,f32,c64 = [buffer(t) for t in (np.float64,np.float32,np.complex64)]
        self._solve = lib.solve_three
        self._solve.argtypes = [ct.c_int,ct.c_int,real,real,real]
        self._solve.restype = ct.c_int
        self._apply = lib.apply_three
        self._apply.argtypes = [ct.c_int,ct.c_int,f32,c64,c64]
        self._apply.restype = ct.c_int

    def solve(self,column,rhs):
        c = np.require(column,dtype=np.float64,requirements=['C','A'])
        h = np.require(rhs,dtype=np.float64,requirements=['C','A'])
        if (not c.ndim or not 1<=c.shape[-1]<=256 or not 0<c.size//c.shape[-1]<2**31 or
                h.shape!=c.shape[:-1]+(3,c.shape[-1]) or not np.isfinite(c).all()
                or not np.isfinite(h).all()):
            raise ValueError('Unexpected pilot covariance dimensions or values')
        n = c.shape[-1]
        x = np.empty_like(h)
        status = self._solve(c.size//n,n,c,h,x)
        if status or not np.isfinite(x).all():
            raise ArithmeticError(f'Invalid Toeplitz system at batch index {status-1}')
        return x

    def apply(self,weight,history):
        w = np.require(weight,dtype=np.float32,requirements=['C','A'])
        y = np.require(history,dtype=np.complex64,requirements=['C','A'])
        if w.ndim!=4:
            raise ValueError('Expected [pilot,AP,user,tap] coefficients')
        p,a,j,n = w.shape
        if j!=3 or y.shape!=(n,p,a,4) or not 1<=n<=256 or not 0<p*a<2**31:
            raise ValueError('Expected three co-pilot users and four antenna streams')
        out = np.empty((j,p,a,4),dtype=np.complex64)
        if self._apply(p*a,n,w,y,out):
            raise ValueError('Invalid FIR dimensions')
        return out

    def filters(self,beta,noise,speeds,history,n):
        p = history.pilots
        users,a = beta.shape
        if users!=3*p or len(speeds)!=users or not 1<=n<=history.taps or noise<=0:
            raise ValueError('Expected three co-pilot users per group')
        table = [spectrum(v,history.carrier,history.block,history.delay,n) for v in speeds]
        corr,shifted = (np.stack(x).reshape(3,p,n) for x in zip(*table))
        slow = beta.reshape(3,p,a)
        variance = slow.sum(0)+noise
        frac = noise/variance
        norm = np.minimum(1.,(1.-history.floor)/np.maximum(1.-frac,1.e-30))
        col = np.einsum('jpa,jpt->pat',slow/variance*norm,corr)
        col[...,0] = 1.
        h = np.broadcast_to(shifted.transpose(1,0,2)[:,None],(p,a,3,n))
        solution = self.solve(col,h)
        reduction = np.einsum('pajt,pajt->jpa',h,solution)
        return solution.astype('f'),reduction


class StructuredForecast(CalibratedForecast):
    """Use the reference processor on shared spectra and speed transitions."""

    def __init__(self,*args,kernels,**kwargs):
        super().__init__(*args,**kwargs)
        self.kernels = kernels
        self.accelerated_blocks = 0

    def observe(self,time,pilots,beta,noise):
        buf = self.predictor
        if self.speed_update is not None or self.speeds is None or buf.speed is not None:
            return super().observe(time,pilots,beta,noise)
        b,users,a = beta.shape
        p = buf.pilots
        if users!=3*p or pilots.shape!=(b,p,a,4):
            raise ValueError('Expected three co-pilot users and four antenna streams')
        std = np.sqrt(beta.reshape(b,3,p,a).sum(1)+noise)
        z = (pilots/std[...,None]).astype(np.complex64)
        estimates = np.empty((b,users,a,4),dtype=np.complex64)
        errors = np.empty_like(beta)
        for i in range(b):
            buf.count = min(buf.taps,buf.count+1)
            buf.start = (buf.start-1)%buf.taps
            buf.history[buf.start] = buf.history[buf.start+buf.taps] = z[i]
            n = buf.taps if buf.count==buf.taps else 1<<(buf.count.bit_length()-1)
            now = time+i*buf.block
            if self.current is None or self.current[0].shape[-1]!=n or now-self.last_fit>=.1-1.e-10:
                self.current = self.kernels.filters(beta[i],noise,self.speeds,buf,n)
                self.last_fit = now
            weight,gain = self.current
            signal = self.kernels.apply(weight,buf.history[buf.start:buf.start+n])
            scale = (beta[i].reshape(3,p,a)/std[i]).reshape(users,a)
            estimates[i] = signal.reshape(users,a,4)*scale[...,None]
            errors[i] = np.maximum(0.,beta[i]-scale**2*gain.reshape(users,a))
            self.accelerated_blocks += 1
        return estimates,errors
