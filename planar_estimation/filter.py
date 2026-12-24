"""Constant-velocity planar tracking with continuous white acceleration noise."""
from dataclasses import dataclass
import math

import numpy as np

H = np.array([[1., 0., 0., 0.], [0., 1., 0., 0.]])
H.setflags(write=False)
MAX_SAMPLES = 100_000


@dataclass(frozen=True)
class Observation:
    time: float
    position: tuple[float, float] | None
    variance: float = 1.0


@dataclass(frozen=True)
class History:
    time: np.ndarray
    predicted: np.ndarray
    predicted_covariance: np.ndarray
    filtered: np.ndarray
    covariance: np.ndarray
    accepted: np.ndarray
    nis: np.ndarray


def scalar(value, *, lower, upper, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.number)) or np.iscomplexobj(value):
        raise ValueError(f"invalid {name}")
    value = float(value)
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"invalid {name}")
    return value


def transition(dt, intensity):
    """Return F and exact discretization Q for state [x, y, vx, vy]."""
    dt = scalar(dt, lower=0, upper=1e4, name="time step")
    q = scalar(intensity, lower=0, upper=1e6, name="acceleration spectral density")
    eye = np.eye(2)
    f = np.eye(4)
    f[:2, 2:] = dt * eye
    cov = q * np.block([[dt**3/3*eye, dt**2/2*eye],
                        [dt**2/2*eye, dt*eye]])
    return f, cov


def covariance(value, size):
    a = np.array(value, dtype=float, copy=True)
    if a.shape != (size, size) or not np.isfinite(a).all():
        raise ValueError("invalid covariance")
    if not np.allclose(a, a.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance is not symmetric")
    a = (a + a.T) / 2
    try:
        np.linalg.cholesky(a)
    except np.linalg.LinAlgError as exc:
        raise ValueError("covariance must be positive definite") from exc
    return a


def sym(a):
    a = (a + a.T) / 2
    if not np.isfinite(a).all():
        raise ValueError("nonfinite covariance")
    return a


def position_ellipse(center, position_covariance, confidence=.95):
    """Gaussian position probability ellipse; semiaxes, orientation modulo pi."""
    center=np.asarray(center,dtype=float)
    if center.shape!=(2,) or not np.isfinite(center).all():
        raise ValueError("invalid ellipse center")
    if type(confidence) not in (int,float) or not 0<confidence<1:
        raise ValueError("confidence must be between zero and one")
    p=covariance(position_covariance,2)
    eigen,vectors=np.linalg.eigh(p)
    q=-2*math.log1p(-confidence)
    angle=math.atan2(vectors[1,1],vectors[0,1])%math.pi if eigen[1]>eigen[0] else 0.0
    return {"center":center.tolist(),"major":float(math.sqrt(eigen[1])*math.sqrt(q)),
            "minor":float(math.sqrt(eigen[0])*math.sqrt(q)),"angle_rad":angle,"confidence":confidence}


def estimate(observations, initial_state, initial_covariance, intensity, gate=None):
    """Initial prior is at the first observation time; None position means dropout.

    gate is an optional upper threshold on the two-dimensional NIS. Rejected
    observations retain the prediction, including its covariance.
    """
    x = np.array(initial_state, dtype=float, copy=True)
    if x.shape != (4,) or not np.isfinite(x).all():
        raise ValueError("invalid initial state")
    p = covariance(initial_covariance, 4)
    transition(0, intensity)
    if gate is not None:
        gate = scalar(gate, lower=1e-12, upper=1e6, name="gate")
    times, xp, pp, xf, pf, decisions, scores = [], [], [], [], [], [], []
    previous = None
    for sample in observations:
        if len(times) >= MAX_SAMPLES:
            raise ValueError("sample limit exceeded")
        if not isinstance(sample, Observation):
            raise ValueError("invalid observation")
        t = scalar(sample.time, lower=-1e12, upper=1e12, name="time")
        r = scalar(sample.variance, lower=1e-12, upper=1e12, name="measurement variance")
        if previous is not None:
            if t <= previous:
                raise ValueError("timestamps must increase strictly")
            f, q = transition(t-previous, intensity)
            x, p = f @ x, sym(f @ p @ f.T + q)
        previous = t
        xp.append(x.copy())
        pp.append(p.copy())
        accepted = False
        nis = float("nan")
        if sample.position is not None:
            z = np.asarray(sample.position, dtype=float)
            if z.shape != (2,) or not np.isfinite(z).all():
                raise ValueError("invalid position")
            residual = z - H @ x
            rmat = np.eye(2)*r
            s = H @ p @ H.T + rmat
            solved = np.linalg.solve(s, residual)
            nis = float(residual @ solved)
            if not math.isfinite(nis) or nis < 0:
                raise ValueError("invalid innovation")
            if gate is None or nis <= gate:
                k = np.linalg.solve(s, H @ p).T
                x = x + k @ residual
                a = np.eye(4) - k @ H
                p = sym(a @ p @ a.T + k @ rmat @ k.T)
                accepted = True
        if not np.isfinite(x).all():
            raise ValueError("nonfinite state")
        times.append(t)
        xf.append(x.copy())
        pf.append(p.copy())
        decisions.append(accepted)
        scores.append(nis)
    if not times:
        raise ValueError("empty observation sequence")
    return History(np.array(times), np.array(xp), np.array(pp),
                   np.array(xf), np.array(pf), np.array(decisions), np.array(scores))


def smooth(history, intensity):
    """Rauch-Tung-Striebel fixed-interval smoother (uses future observations)."""
    x = history.filtered.copy()
    p = history.covariance.copy()
    for i in range(len(x)-2, -1, -1):
        f, _ = transition(history.time[i+1]-history.time[i], intensity)
        c = np.linalg.solve(history.predicted_covariance[i+1],
                            f @ history.covariance[i]).T
        x[i] += c @ (x[i+1]-history.predicted[i+1])
        p[i] = sym(p[i]+c @ (p[i+1]-history.predicted_covariance[i+1]) @ c.T)
    return x, p
