"""Limit a study command and its children to the fastest Windows CPU class.

Example: python scripts/wcl_host.py wcl_eval --help
This wrapper changes only its own affinity and child environment. On other
platforms it preserves existing restrictions, such as a taskset allocation.
"""
import argparse
import ctypes
import os
from pathlib import Path
import struct
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
COMMANDS = ('wcl_data','wcl_fit','wcl_teacher','wcl_distill','wcl_adapt','wcl_eval',
            'wcl_diagnostics','wcl_stats','wcl_audit','wcl_confirm','wcl_latency','wcl_pair_stats',
            'plot_wcl','wcl_geometry','wcl_native_replay')
CHECK_MASK = ('wcl_data','wcl_adapt','wcl_eval','wcl_diagnostics','wcl_latency','wcl_native_replay')


def fastest_mask(records,allowed):
    """Parse variable-size SYSTEM_CPU_SET_INFORMATION entries for one CPU group."""
    pos,levels = 0,{}
    while pos<len(records):
        if len(records)-pos<8:
            raise ValueError('Truncated CPU set header')
        size,kind = struct.unpack_from('<II',records,pos)
        if size<8 or size>len(records)-pos:
            raise ValueError('Invalid CPU set record')
        if kind==0:
            if size<20:
                raise ValueError('Truncated CPU set information')
            group,index = struct.unpack_from('<HB',records,pos+12)
            efficiency = records[pos+18]
            if group!=0 or index>=64:
                raise ValueError('This launcher supports a single Windows CPU group')
            levels[efficiency] = levels.get(efficiency,0)|(1<<index)
        pos += size
    if not levels or not allowed & levels[max(levels)]:
        raise ValueError('No performance-class CPUs are available under the current affinity')
    return allowed & levels[max(levels)]


def bind():
    if os.name!='nt':
        if hasattr(os,'sched_getaffinity'):
            return sum(1<<i for i in os.sched_getaffinity(0))
        return None
    from ctypes import wintypes as w
    kernel = ctypes.WinDLL('kernel32',use_last_error=True)
    current = w.HANDLE(-1)
    info = kernel.GetSystemCpuSetInformation
    info.argtypes = [w.LPVOID,w.DWORD,ctypes.POINTER(w.DWORD),w.HANDLE,w.DWORD]
    info.restype = w.BOOL
    count = w.DWORD()
    if not info(None,0,ctypes.byref(count),current,0) and ctypes.get_last_error()!=122:
        raise ctypes.WinError(ctypes.get_last_error())
    buf = ctypes.create_string_buffer(count.value)
    if not info(buf,len(buf),ctypes.byref(count),current,0):
        raise ctypes.WinError(ctypes.get_last_error())
    get = kernel.GetProcessAffinityMask
    get.argtypes = [w.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    get.restype = w.BOOL
    allowed,system = ctypes.c_size_t(),ctypes.c_size_t()
    if not get(current,ctypes.byref(allowed),ctypes.byref(system)):
        raise ctypes.WinError(ctypes.get_last_error())
    mask = fastest_mask(buf.raw[:count.value],allowed.value)
    set_mask = kernel.SetProcessAffinityMask
    set_mask.argtypes = [w.HANDLE,ctypes.c_size_t]
    set_mask.restype = w.BOOL
    if not set_mask(current,mask):
        raise ctypes.WinError(ctypes.get_last_error())
    if not get(current,ctypes.byref(allowed),ctypes.byref(system)) or allowed.value!=mask:
        raise OSError('CPU restriction could not be verified')
    return mask


def command(script,arguments,mask):
    if script not in COMMANDS:
        raise ValueError('Unknown study command')
    args = [sys.executable,'-B','-u',str(ROOT/'scripts'/f'{script}.py'),*arguments]
    if script in CHECK_MASK or (script=='wcl_confirm' and 'run' in arguments):
        if any(s=='--affinity' or s.startswith('--affinity=') for s in arguments):
            raise ValueError('This launcher sets --affinity from the process mask')
        if mask is not None:
            args.extend(['--affinity',str(mask)])
    return args


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('script',choices=('probe',*COMMANDS))
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    a = p.parse_args()
    mask = bind()
    print('Study affinity',mask,'logical CPUs',None if mask is None else mask.bit_count(),
          file=sys.stderr,flush=True)
    if a.script=='probe':
        return 0
    env = os.environ.copy()
    for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        env[key] = '1'
    return subprocess.call(command(a.script,a.arguments,mask),cwd=ROOT,env=env)


if __name__=='__main__':
    raise SystemExit(main())
