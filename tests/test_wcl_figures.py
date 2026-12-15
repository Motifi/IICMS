"""Figure inputs remain bound to the deterministic trial summaries."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from scripts.peer_control import digest,write
from scripts.plot_wcl import mechanisms,panel,run
from scripts.wcl_stats import csv_table


class Figures(unittest.TestCase):
    def test_changed_summary_or_unfinished_panel_cannot_generate_figures(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            rows = [dict(name=n,speed=v,mbps=730) for v in [3,30] for n in ['one','two']]
            csv_table(root/'speeds.csv',rows)
            csv_table(root/'contrasts.csv',[dict(control='two',speed='mean')])
            hashes = {f.name:digest(f) for f in root.glob('*.csv')}
            write(root/'analysis.json',dict(selected='one',hashes=hashes))
            self.assertEqual(panel(root)['speeds'],[3,30])
            csv_table(root/'speeds.csv',rows[:-1])
            with self.assertRaises(ValueError):
                panel(root)
            with self.assertRaises(FileNotFoundError):
                run(root,root/'out')
            self.assertFalse((root/'out').exists())

    def test_zero_variance_is_plotted_without_pseudocounts(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            csv_table(root/'pilot.csv',[dict(profile='base',speed=v,method=n,top1=.1)
                       for n in ('single','common') for v in (3,30)])
            csv_table(root/'twins.csv',[dict(speed=3,independent_var=2.,paired_var=0.)])
            write(root/'completed.json',dict(hashes={f.name:digest(f) for f in root.glob('*.csv')}))
            with patch('scripts.plot_wcl.save') as mock:
                mechanisms(root,root)
                fig = mock.call_args.args[0]
                try:
                    self.assertEqual(fig.axes[1].get_yscale(),'linear')
                    self.assertEqual(list(fig.axes[1].lines[-1].get_ydata()),[0.])
                finally:
                    plt.close(fig)
