"""Reproducible offline simulation with irregular sampling and measurement faults."""
import numpy as np
from .filter import Observation, estimate, smooth, transition

GATE_99 = 9.210340371976184
PRIOR_MEAN = np.array([0., 0., 1., .4])
PRIOR_COV = np.diag([4., 4., 1., 1.])
INTENSITY = .15


def scenario(seed, count=240, faults=True):
    if type(seed) is not int or not 0 <= seed < 2**32 or type(count) is not int or not 2 <= count <= 10_000:
        raise ValueError("invalid seed or sample count")
    rng = np.random.Generator(np.random.PCG64(seed))
    truth = rng.multivariate_normal(PRIOR_MEAN, PRIOR_COV)
    times, states, observations, labels = [], [], [], []
    t = 0.
    for i in range(count):
        if i:
            dt = float(rng.uniform(.1, .35))
            f, q = transition(dt, INTENSITY)
            truth = f @ truth + rng.multivariate_normal(np.zeros(4), q)
            t += dt
        z = truth[:2] + rng.normal(0, 1, 2)
        label = "clean"
        if faults and (count//3 <= i < count//3+min(20,count//10)):
            label = "missing"
            z = None
        elif faults and i > 0 and rng.random() < .05:
            label = "outlier"
            z += rng.normal(0, 15, 2)
        observations.append(Observation(t, None if z is None else tuple(z), 1.))
        labels.append(label)
        times.append(t)
        states.append(truth.copy())
    return observations, np.asarray(states), np.asarray(labels)


def rmse(truth, prediction):
    error = truth[:, :2] - prediction[:, :2]
    return float(np.sqrt(np.mean(np.sum(error**2, axis=1))))


def position_coverage(truth, states, covariances, confidence=.95):
    """Observed inclusion fraction in model-based position ellipses."""
    delta=truth[:,:2]-states[:,:2]
    scores=np.einsum("ni,ni->n",delta,np.linalg.solve(covariances[:,:2,:2],delta[:,:,None])[:,:,0])
    return float(np.mean(scores<=-2*np.log1p(-confidence)))


def run_trial(seed, count=240, faults=True):
    obs, truth, labels = scenario(seed,count,faults)
    plain = estimate(obs, PRIOR_MEAN, PRIOR_COV, INTENSITY)
    gated = estimate(obs, PRIOR_MEAN, PRIOR_COV, INTENSITY, gate=GATE_99)
    xs, ps = smooth(gated,INTENSITY)
    available = labels != "missing"
    outliers = labels == "outlier"
    clean = labels == "clean"
    result = {
        "seed":seed,"count":count,"faults":faults,
        "position_coverage":{"confidence":.95,"samples":count,
                             "plain":position_coverage(truth,plain.filtered,plain.covariance),
                             "gated":position_coverage(truth,gated.filtered,gated.covariance),
                             "smoothed":position_coverage(truth,xs,ps)},
        "plain_position_rmse":rmse(truth,plain.filtered),
        "gated_position_rmse":rmse(truth,gated.filtered),
        "smoothed_position_rmse":rmse(truth,xs),
        "outliers":int(outliers.sum()),
        "rejected_outliers":int((outliers & ~gated.accepted).sum()),
        "clean":int(clean.sum()),
        "rejected_clean":int((clean & ~gated.accepted).sum()),
        "missing":int((~available).sum()),
        "mean_plain_nis":float(np.mean(plain.nis[available])) if available.any() else None,
        "min_smoothed_covariance_eigenvalue":float(np.linalg.eigvalsh(ps).min())
    }
    return result, obs, truth, plain, gated, xs


def benchmark(trials=64,count=240,seed=2026,faults=True):
    if type(trials) is not int or not 1 <= trials <= 256 or trials*count > 100_000:
        raise ValueError("invalid benchmark size")
    rows=[run_trial(seed+i,count,faults)[0] for i in range(trials)]
    metrics={}
    for name in ("plain_position_rmse","gated_position_rmse","smoothed_position_rmse"):
        values=np.array([r[name] for r in rows])
        metrics[name]={"median":float(np.median(values)),"mean":float(np.mean(values)),
                       "p90":float(np.quantile(values,.9))}
    return {"schema":1,"numpy":np.__version__,"seed":seed,"trials":trials,"samples_per_trial":count,
            "faults":faults,"gate_nis":GATE_99,"position_rmse_units":"synthetic length units",
            "summary":metrics,"results":rows}
