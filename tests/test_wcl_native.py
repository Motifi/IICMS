"""Synthetic checks for the optional structured CPU pilot update."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scripts.wcl_heterogeneous import group_filters
from scripts.wcl_native import PilotKernels
from scripts.wcl_native_replay import compare


ROOT = Path(__file__).resolve().parents[1]


def kernel_check(directory):
    # A separate interpreter releases the Windows DLL before temporary cleanup.
    op = PilotKernels(directory)
    rng = np.random.default_rng(261215)
    for n in (1,2,3,7,16,32,64,192,256):
        m = np.arange(n)
        c = .999*np.cos(rng.uniform(0.,3.,(5,3,1))*m).mean(1)
        c[:,0] = 1.
        h = rng.standard_normal((5,3,n))
        dense = c[:,np.abs(m[:,None]-m)]
        result = op.solve(c,h)
        np.testing.assert_allclose(result@dense,h,atol=2.e-8,rtol=1.e-8)
        x = rng.normal(size=(2,5,3,n)).astype('f')
        # A strided input must be converted before calling the C routine.
        y = (rng.normal(size=(n,2,10,4))+1j*rng.normal(size=(n,2,10,4))).astype('F')[:,:,::2]
        expected = np.einsum('pajt,tpan->jpan',x,y)
        np.testing.assert_allclose(op.apply(x,y),expected,atol=1.e-4,rtol=1.e-5)
    history = SimpleNamespace(taps=64,pilots=10,carrier=1.9,block=.0025,delay=.0010715,floor=.001)
    for n in (1,16,64):
        speed = tuple(rng.permutation(np.linspace(9.,15.,30)))
        args = (10.**rng.uniform(-18.,-6.,(30,30)),1.e-13,speed,history,n)
        new = op.filters(*args)
        reference = group_filters(*args)
        for a,b in zip(new,reference):
            np.testing.assert_allclose(a,b,atol=1.e-6,rtol=1.e-5)
    with np.testing.assert_raises(ArithmeticError):
        op.solve(np.array([1.,1.1]),np.ones((3,2)))
    with np.testing.assert_raises(ValueError):
        op.solve(np.ones((2,3)),np.ones((2,1,3)))
    with np.testing.assert_raises(ValueError):
        op.solve(np.ones((1,257)),np.ones((1,3,257)))
    with np.testing.assert_raises(ValueError):
        op.apply(x,y[...,:2])
    with np.testing.assert_raises(ValueError):
        op.apply(x[:,:,:2],y)
    with np.testing.assert_raises(FileExistsError):
        PilotKernels(directory)


class Native(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gcc'),'Optional GCC CPU replay')
    def test_local_kernels(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable,'-B','-c',
                'import sys\nfrom tests.test_wcl_native import kernel_check\nkernel_check(sys.argv[1])',
                str(Path(tmp)/'build')],cwd=ROOT,check=True)

    def test_replay_rejects_mismatched_realizations_and_reports_changes(self):
        info = dict(layout=1,speed=12,scenario='trace',first='reset',affinity=15,
                    extra_bits=123,satisfied=10,accelerated_blocks=0)
        batch = dict(actions=np.zeros((2,3),int),ue=np.ones((2,3)),loads=np.ones((2,4)))
        new = {k:x.copy() for k,x in batch.items()}
        new['ue'][0,2] += .5
        new['actions'][0,0] = 1
        result = compare((info,batch),(dict(info,accelerated_blocks=80),new))
        self.assertEqual(result['changed'],1)
        self.assertEqual(result['difference_mbps'],.25)
        with self.assertRaises(ValueError):
            compare((info,batch),(dict(info,scenario='other'),new))
        with self.assertRaises(ValueError):
            compare((info,batch),(info,dict(new,loads=new['loads'][:1])))
