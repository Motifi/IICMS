"""Synthetic Windows CPU groups without changing the test runner's affinity."""
import struct
import unittest

from scripts.wcl_host import command,fastest_mask


def record(index,level,group=0):
    entry = bytearray(32)
    struct.pack_into('<IIII',entry,0,len(entry),0,100+index,0)
    struct.pack_into('<HBB',entry,12,group,index,index//2)
    entry[18] = level
    return entry


class Host(unittest.TestCase):
    def test_highest_class_and_preexisting_restriction(self):
        data = b''.join(record(i,h) for i,h in enumerate([0,6,0,6,6]))
        self.assertEqual(fastest_mask(data,31),26)
        self.assertEqual(fastest_mask(data,15),10)
        self.assertEqual(fastest_mask(record(3,0)+record(5,0),63),40)
        with self.assertRaises(ValueError):
            fastest_mask(data,1)
        for bad in [b'',b'a',data[:-2],record(2,0,1),bytes(32)]:
            with self.assertRaises(ValueError):
                fastest_mask(bad,255)

    def test_worker_check_cannot_conflict(self):
        for k in ('wcl_eval','wcl_adapt','wcl_latency','wcl_diagnostics','wcl_data','wcl_native_replay'):
            self.assertEqual(command(k,[],15)[-2:],['--affinity','15'])
        self.assertEqual(command('wcl_confirm',['--root','x','run'],15)[-2:],['--affinity','15'])
        self.assertNotIn('--affinity',command('wcl_confirm',['--root','x','register'],15))
        self.assertNotIn('--affinity',command('wcl_fit',[],15))
        for args in (['--affinity','7'],['--affinity=7']):
            with self.assertRaises(ValueError):
                command('wcl_eval',args,15)
        with self.assertRaises(ValueError):
            command('../outside',[],15)
