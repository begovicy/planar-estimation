import csv
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

class ExportTests(unittest.TestCase):
    def invoke(self, *args):
        proc = subprocess.run([sys.executable,"-m","planar_estimation.cli","fit","examples/observations.csv",
                              "--initial","0","0","1","0","--prior-variance","4","4","1","1",
                              "--intensity","0.15","--smooth",*args],cwd=ROOT,capture_output=True,text=True,check=True)
        return proc.stdout

    def test_csv_matches_json(self):
        records = json.loads(self.invoke())["samples"]
        rows = list(csv.DictReader(io.StringIO(self.invoke("--format","csv"))))
        self.assertEqual(len(records),len(rows))
        for expected,actual in zip(records,rows):
            self.assertEqual(float(actual["time"]),expected["time"])
            self.assertEqual(int(actual["accepted"]),int(expected["accepted"]))
            self.assertEqual(actual["nis"],"" if expected["nis"] is None else str(expected["nis"]))
            for i,key in enumerate(("x","y","vx","vy")):
                self.assertAlmostEqual(float(actual[key]),expected["state"][i])
                self.assertAlmostEqual(float(actual["var_"+key]),expected["covariance"][i][i])
                self.assertAlmostEqual(float(actual["smooth_"+key]),expected["smoothed"][i])
                self.assertAlmostEqual(float(actual["smooth_var_"+key]),expected["smoothed_covariance"][i][i])
