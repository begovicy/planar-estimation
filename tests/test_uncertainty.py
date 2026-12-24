import unittest
import numpy as np
from planar_estimation.filter import position_ellipse
from planar_estimation.experiment import run_trial
class UncertaintyTests(unittest.TestCase):
    def test_axes_and_orientation(self):
        e=position_ellipse([2,3],[[4,0],[0,1]],.95)
        q=-2*np.log(.05)
        self.assertAlmostEqual(e["major"],2*np.sqrt(q))
        self.assertAlmostEqual(e["minor"],np.sqrt(q))
        self.assertAlmostEqual(e["angle_rad"],0)
        self.assertEqual(e["center"],[2,3])
    def test_rotated_covariance(self):
        e=position_ellipse([0,0],[[2,1],[1,2]],.95)
        self.assertAlmostEqual(e["angle_rad"],np.pi/4)
    def test_bad_input(self):
        for c in ([[1,2],[2,1]],[[1,2],[0,1]],[[0,0],[0,0]]):
            with self.assertRaises(ValueError):position_ellipse([0,0],c)
        for level in (0,1,True,float("nan")):
            with self.assertRaises(ValueError):position_ellipse([0,0],np.eye(2),level)
    def test_trial_coverage(self):
        r,*_=run_trial(42,40)
        self.assertEqual(r["position_coverage"]["samples"],40)
        self.assertEqual(r["position_coverage"]["confidence"],.95)
        for key in ("plain","gated","smoothed"):
            self.assertGreaterEqual(r["position_coverage"][key],0)
            self.assertLessEqual(r["position_coverage"][key],1)
