import unittest
import numpy as np
from planar_estimation import Observation, estimate, smooth, transition
from planar_estimation.filter import H
from planar_estimation.experiment import run_trial, benchmark


def batch_reference(obs,x0,p0,q):
    """Solve the joint Gaussian posterior using independent block least squares."""
    n=len(obs)
    a=np.zeros((4*n,4*n)); b=np.zeros(4*n)
    prior=np.linalg.solve(p0,np.eye(4))
    a[:4,:4]+=prior
    b[:4]+=prior@x0
    for i,o in enumerate(obs):
        j=slice(4*i,4*i+4)
        if i:
            dt=o.time-obs[i-1].time
            # Independently construct the model in scalar entries.
            f=np.array([[1,0,dt,0],[0,1,0,dt],[0,0,1,0],[0,0,0,1.]])
            w=q*np.array([[dt**3/3,0,dt**2/2,0],[0,dt**3/3,0,dt**2/2],
                          [dt**2/2,0,dt,0],[0,dt**2/2,0,dt]])
            wi=np.linalg.solve(w,np.eye(4))
            k=slice(4*(i-1),4*i)
            a[k,k]+=f.T@wi@f
            a[k,j]-=f.T@wi
            a[j,k]-=wi@f
            a[j,j]+=wi
        if o.position is not None:
            a[j,j]+=H.T@H/o.variance
            b[j]+=H.T@np.array(o.position)/o.variance
    return np.linalg.solve(a,b).reshape(n,4),np.linalg.solve(a,np.eye(4*n))


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.x=np.array([0.,0.,1.,2.])
        self.p=np.diag([2.,3.,4.,5.])
    def test_transition_composition(self):
        a,q=transition(.7,.3); b,r=transition(1.3,.3); c,s=transition(2,.3)
        np.testing.assert_allclose(b@a,c,atol=1e-14)
        np.testing.assert_allclose(b@q@b.T+r,s,atol=1e-14)
    def test_missing_measurement(self):
        h=estimate([Observation(0,None),Observation(2,None)],self.x,self.p,0)
        np.testing.assert_allclose(h.filtered[-1],[2,4,1,2])
        self.assertTrue(np.isnan(h.nis).all())
    def test_scalar_update(self):
        h=estimate([Observation(0,(3,4),1)],self.x,self.p,0)
        np.testing.assert_allclose(h.filtered[0],[2,3,1,2])
        np.testing.assert_allclose(np.diag(h.covariance[0]),[2/3,.75,4,5])
        self.assertAlmostEqual(h.nis[0],7)
    def test_rejected_outlier(self):
        h=estimate([Observation(0,(100,100))],self.x,self.p,0,9.21)
        self.assertFalse(h.accepted[0])
        np.testing.assert_array_equal(h.filtered[0],self.x)
        np.testing.assert_array_equal(h.covariance[0],self.p)
    def test_batch_posterior(self):
        obs=[Observation(0,(1,2)),Observation(.5,None),Observation(1.2,(2,3),.4),Observation(2.8,(3,7),2)]
        for q in (.1,1,4):
            h=estimate(obs,self.x,self.p,q)
            xs,ps=smooth(h,q)
            exact, cov=batch_reference(obs,self.x,self.p,q)
            np.testing.assert_allclose(xs,exact,atol=1e-8)
            for i,p in enumerate(ps):
                np.testing.assert_allclose(p,cov[4*i:4*i+4,4*i:4*i+4],atol=1e-8)
            np.testing.assert_allclose(xs[-1],h.filtered[-1])
    def test_filtered_prefix_reference(self):
        obs=[Observation(0,(0,0)),Observation(.2,(.2,.1)),Observation(1,None),Observation(2,(2,3))]
        h=estimate(obs,self.x,self.p,.5)
        for i in range(len(obs)):
            mean,cov=batch_reference(obs[:i+1],self.x,self.p,.5)
            np.testing.assert_allclose(h.filtered[i],mean[-1],atol=1e-8)
            np.testing.assert_allclose(h.covariance[i],cov[-4:,-4:],atol=1e-8)
    def test_psd_and_smoother(self):
        _,_,_,_,h,_=run_trial(20,count=100)
        _,p=smooth(h,.15)
        self.assertGreater(np.linalg.eigvalsh(p).min(),-1e-10)
        self.assertGreater(np.linalg.eigvalsh(h.covariance-p).min(),-1e-9)
    def test_invalid_inputs(self):
        for obs in ([],[Observation(1,None),Observation(1,None)],
                    [Observation(0,(float("nan"),0))],[Observation(0,(1,2),0)]):
            with self.assertRaises(ValueError):estimate(obs,self.x,self.p,.1)
        for p in (np.zeros((4,4)),np.diag([1.,1,1,-1])):
            with self.assertRaises(ValueError):estimate([Observation(0,None)],self.x,p,.1)
    def test_seed_reproducibility(self):
        a=benchmark(3,80,42)
        self.assertEqual(a,benchmark(3,80,42))
    def test_clean_innovation_mean(self):
        b=benchmark(16,160,1024,False)
        mean=np.mean([r["mean_plain_nis"] for r in b["results"]])
        self.assertTrue(1.7<mean<2.3,mean)
