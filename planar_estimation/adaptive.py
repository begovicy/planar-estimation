"""Two-mode interacting multiple model filter with contaminated observations.

Modes differ in acceleration spectral density. Measurement likelihood is a
two-component Gaussian mixture; conditional posteriors are moment matched.
All inference is causal. Mode transitions are per observation interval.
"""
from dataclasses import dataclass
import math
import numpy as np
from .filter import Observation, H, MAX_SAMPLES, scalar, covariance, sym, transition

@dataclass(frozen=True)
class AdaptiveHistory:
    time: np.ndarray
    filtered: np.ndarray
    covariance: np.ndarray
    maneuver_probability: np.ndarray
    outlier_probability: np.ndarray
    log_predictive_density: np.ndarray

def normalize(logw):
    peak = float(np.max(logw))
    if not math.isfinite(peak):
        raise ValueError("Degenerate likelihood")
    w = np.exp(logw-peak)
    total = float(w.sum())
    return w/total, peak+math.log(total)

def moments(weights, means, covs):
    x = np.einsum("i,ij->j",weights,means)
    delta = means-x
    p = np.einsum("i,ijk->jk",weights,covs) + np.einsum("i,ij,ik->jk",weights,delta,delta)
    return x,sym(p)

def measurement(x,p,z,variance,epsilon,scale):
    """Exact two-Gaussian posterior moments for a single Gaussian prior."""
    residual=z-H@x
    means=[];covs=[];logs=[]
    for weight,factor in ((1-epsilon,1.),(epsilon,scale)):
        r=np.eye(2)*(variance*factor)
        s=H@p@H.T+r
        L=np.linalg.cholesky(s)
        q=np.linalg.solve(L,residual)
        gain=np.linalg.solve(s,H@p).T
        a=np.eye(4)-gain@H
        means.append(x+gain@residual)
        covs.append(sym(a@p@a.T+gain@r@gain.T))
        logs.append(math.log(weight)-math.log(2*math.pi)-np.log(np.diag(L)).sum()-.5*(q@q) if weight else -np.inf)
    weights,logp=normalize(np.asarray(logs))
    mean,cov=moments(weights,np.asarray(means),np.asarray(covs))
    return mean,cov,float(weights[1]),logp

def adaptive_estimate(observations, initial_state, initial_covariance, *,
                      intensities=(.15,8.), switch=((.97,.03),(.15,.85)),
                      initial_mode=(.95,.05), contamination=.05, inflation=225.):
    """IMM with two acceleration modes and moment-matched measurement mixture.

    The approximate posterior retains between-component uncertainty.
    Missing observations yield NaN outlier probability and predictive density.
    """
    x=np.asarray(initial_state,dtype=float)
    if x.shape!=(4,) or not np.isfinite(x).all():raise ValueError("Invalid initial state")
    p=covariance(initial_covariance,4)
    if len(intensities)!=2:raise ValueError("Two intensities required")
    lo,hi=[scalar(q,lower=0,upper=1e6,name="intensity") for q in intensities]
    if hi<lo:raise ValueError("Intensities must be ordered")
    T=np.asarray(switch,dtype=float);w=np.asarray(initial_mode,dtype=float)
    if T.shape!=(2,2) or not np.isfinite(T).all() or np.any(T<=0) or not np.allclose(T.sum(axis=1),1,rtol=0,atol=1e-12):
        raise ValueError("Invalid mode transition matrix")
    if w.shape!=(2,) or not np.isfinite(w).all() or np.any(w<=0) or abs(w.sum()-1)>1e-12:
        raise ValueError("Invalid initial mode probabilities")
    T=T/T.sum(axis=1,keepdims=True);w=w/w.sum()
    epsilon=scalar(contamination,lower=0,upper=.999999,name="contamination")
    scale=scalar(inflation,lower=1,upper=1e8,name="inflation")
    X=np.stack((x,x));P=np.stack((p,p));previous=None
    times=[];states=[];covs=[];modes=[];outliers=[];densities=[]
    for sample in observations:
        if len(times)>=MAX_SAMPLES or not isinstance(sample,Observation):raise ValueError("Invalid sample or sample limit")
        t=scalar(sample.time,lower=-1e12,upper=1e12,name="time")
        r=scalar(sample.variance,lower=1e-12,upper=1e12,name="variance")
        if previous is not None:
            dt=t-previous
            if dt<=0:raise ValueError("Timestamps must strictly increase")
            joint=w[:,None]*T
            prior=joint.sum(axis=0)
            next_x=[];next_p=[]
            for j,q in enumerate((lo,hi)):
                mix,cov=moments(joint[:,j]/prior[j],X,P)
                f,Q=transition(dt,q)
                next_x.append(f@mix);next_p.append(sym(f@cov@f.T+Q))
            X=np.asarray(next_x);P=np.asarray(next_p);w=prior
        previous=t
        outlier=logp=float("nan")
        if sample.position is not None:
            z=np.asarray(sample.position,dtype=float)
            if z.shape!=(2,) or not np.isfinite(z).all():raise ValueError("Invalid position")
            updates=[measurement(X[j],P[j],z,r,epsilon,scale) for j in range(2)]
            logw=np.full(2,-np.inf)
            positive=w>0
            logw[positive]=np.log(w[positive])
            w,logp=normalize(logw+np.array([u[3] for u in updates]))
            X=np.asarray([u[0] for u in updates]);P=np.asarray([u[1] for u in updates])
            outlier=float(w@np.array([u[2] for u in updates]))
        mean,cov=moments(w,X,P)
        if not np.isfinite(mean).all():raise ValueError("Nonfinite state")
        times.append(t);states.append(mean);covs.append(cov)
        modes.append(w[1]);outliers.append(outlier);densities.append(logp)
    if not times:raise ValueError("Empty observation sequence")
    return AdaptiveHistory(*(np.asarray(v) for v in (times,states,covs,modes,outliers,densities)))
