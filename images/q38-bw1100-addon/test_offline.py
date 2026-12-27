import csv
import json
from pathlib import Path
from statistics import mean
import tempfile
import unittest

from build import ROOT, FILES, build
from deploy import unpack, command
from payload.serve import transform


class Release(unittest.TestCase):
    def test_archive(self):
        data, _, _ = build()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            unpack(data, path)
            self.assertEqual(set(FILES), {f.name for f in path.iterdir()})
            specs = json.loads((path/'files.json').read_bytes())
            self.assertEqual(len(specs), 25)
            for name, spec in specs.items():
                if isinstance(spec[2], str):
                    self.assertEqual(transform(name, b'', spec), (path/spec[2]).read_bytes())
                with self.assertRaises(ValueError):
                    transform(name, b'wrong', spec)
            with self.assertRaises(ValueError):
                unpack(data[:-1], path)

    def test_modes(self):
        path = Path('/work/addon')
        cpu = command('/weights', path)
        self.assertIn('--network=none', cpu)
        self.assertFalse(any(a.startswith('--device') for a in cpu))
        run = command('/weights', path, True)
        self.assertIn('--device=/dev/mkfd', run)
        self.assertIn('type=bind,src=/weights,dst=/model,readonly', run)
        self.assertEqual(run[-1], '--start')

    def test_performance(self):
        def rows(name):
            with (ROOT/name).open() as f:
                return list(csv.DictReader(f))
        batches = rows('batches.csv')
        turns = rows('turns.csv')
        self.assertEqual((len(batches), len(turns)), (3, 15))
        for b in batches:
            self.assertEqual(int(b['tokens']), 32*5*1024)
            self.assertEqual(int(b['peak']), 32)
            group = [t for t in turns if t['batch'] == b['batch']]
            self.assertEqual([int(t['turn']) for t in group], list(range(1, 6)))
            self.assertTrue(all(int(t['n']) == 32 for t in group))
        for names, rate, ttft, decode in [(['route1','route2'],935.82,19.324,38.357),
                                          (['origin'],812.80,37.186,40.667)]:
            batch = [b for b in batches if b['batch'] in names]
            wall = sum(float(b['wall_s']) for b in batch)
            total = sum(int(b['tokens']) for b in batch)
            ts = [t for t in turns if t['batch'] in names]
            first = mean(float(t['ttft']) for t in ts if t['turn']=='1')
            later = mean(float(t['decode']) for t in ts if t['turn']!='1')
            print(names, total, wall, total/wall, first, later)
            self.assertEqual((round(total/wall,2),round(first,3),round(later,3)), (rate,ttft,decode))


if __name__ == '__main__':
    unittest.main()
