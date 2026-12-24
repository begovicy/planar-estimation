import unittest
import numpy as np
from planar_estimation.adaptive import adaptive_estimate, measurement
from planar_estimation.filter import Observation,estimate
from planar_estimation.experiment import scenario,PRIOR_MEAN,PRIOR_COV

class AdaptiveTests(unittest.TestCase):
    def test_exact_single_update(self):
        x=np.zeros(4);p=np.eye(4);z=np.array([3.,-2.])
        m,c,w,lp=measurement(x,p,z,1.,.1,25.)
        # Independently compute posterior from information matrices.
        H=np.eye(4)[:2];means=[];covs=[];weights=[]
        for prob,r in [(.9,1.),(.1,25.)]:
            C=np.linalg.inv(np.linalg.inv(p)+H.T@H/r)
            means.append(C@(H.T@z/r));covs.append(C)
            weights.append(prob*np.exp(-z@z/(2*(1+r)))/(2*np.pi*(1+r)))
        weights=np.array(weights)/sum(weights)
        expected=weights@np.array(means)
        cov=sum(a*(C+np.outer(v-expected,v-expected)) for a,C,v in zip(weights,covs,means))
        np.testing.assert_allclose(m,expected,atol=1e-12)
        np.testing.assert_allclose(c,cov,atol=1e-12)
        self.assertAlmostEqual(w,weights[1])
    def test_reduction_to_kalman(self):
        obs,_,_=scenario(123,50,False)
        ref=estimate(obs,PRIOR_MEAN,PRIOR_COV,.15)
        r=adaptive_estimate(obs,PRIOR_MEAN,PRIOR_COV,intensities=(.15,.15),contamination=0)
        np.testing.assert_allclose(r.filtered,ref.filtered,atol=1e-10)
        np.testing.assert_allclose(r.covariance,ref.covariance,atol=1e-10)
    def test_causal_and_positive_covariance(self):
        obs,_,_=scenario(42,100,True)
        a=adaptive_estimate(obs,PRIOR_MEAN,PRIOR_COV)
        b=adaptive_estimate(obs[:50],PRIOR_MEAN,PRIOR_COV)
        np.testing.assert_array_equal(a.filtered[:50],b.filtered)
        self.assertGreater(np.linalg.eigvalsh(a.covariance).min(),0)
        self.assertTrue(np.all((a.maneuver_probability>=0)&(a.maneuver_probability<=1)))
        self.assertTrue(np.all(np.isnan(a.outlier_probability[[o.position is None for o in obs]])))
    def test_outlier_likelihood(self):
        obs=[Observation(0,(0,0)),Observation(1,(50,50))]
        r=adaptive_estimate(obs,np.zeros(4),np.eye(4))
        self.assertGreater(r.outlier_probability[-1],.99)
    def test_reject_invalid_inputs(self):
        obs=[Observation(0,(0,0))]
        for kw in [{"contamination":1},{"inflation":.1},{"intensities":(2,1)},{"switch":((1,0),(0,1))}]:
            with self.assertRaises(ValueError):adaptive_estimate(obs,np.zeros(4),np.eye(4),**kw)
        with self.assertRaises(ValueError):adaptive_estimate(obs*2,np.zeros(4),np.eye(4))
if __name__=="__main__":unittest.main()
