"""Paired causal comparison on clean, contaminated, and maneuvering synthetic data."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from planar_estimation.adaptive import adaptive_estimate
from planar_estimation.filter import estimate,Observation,transition
from planar_estimation.experiment import scenario,rmse,position_coverage,PRIOR_MEAN,PRIOR_COV,GATE_99

def maneuver(seed,n=240):
    rng=np.random.default_rng(seed)
    x=rng.multivariate_normal(PRIOR_MEAN,PRIOR_COV)
    obs=[];truth=[];labels=[];t=0
    for i in range(n):
        if i:
            dt=float(rng.uniform(.1,.35));t+=dt
            q=8. if 70<=i<110 or 160<=i<190 else .15
            F,Q=transition(dt,q);x=F@x+rng.multivariate_normal(np.zeros(4),Q)
        z=x[:2]+rng.normal(0,1,2);label="clean"
        if 80<=i<95:z=None;label="missing"
        elif rng.random()<.05:z+=rng.normal(0,15,2);label="outlier"
        obs.append(Observation(t,None if z is None else tuple(z)))
        truth.append(x.copy());labels.append(label)
    return obs,np.array(truth),np.array(labels)

def trial(seed,kind):
    obs,truth,labels=maneuver(seed) if kind=="maneuver" else scenario(seed,240,kind=="faults")
    plain=estimate(obs,PRIOR_MEAN,PRIOR_COV,.15)
    gated=estimate(obs,PRIOR_MEAN,PRIOR_COV,.15,gate=GATE_99)
    adapt=adaptive_estimate(obs,PRIOR_MEAN,PRIOR_COV)
    results={}
    for name,x,P in [("plain",plain.filtered,plain.covariance),("gated",gated.filtered,gated.covariance),("adaptive",adapt.filtered,adapt.covariance)]:
        results[name]={"rmse":rmse(truth,x),"coverage":position_coverage(truth,x,P)}
    return {"seed":seed,"metrics":results},obs,truth,plain,gated,adapt

def main():
    report={"schema":1,"seed_start":8200,"trials_per_condition":32,"numpy":np.__version__,
            "parameters":{"intensities":[.15,8.],"switch":[[.97,.03],[.15,.85]],"contamination":.05,"inflation":225.},"conditions":{}}
    for kind in ("clean","faults","maneuver"):
        rows=[trial(seed,kind)[0] for seed in range(8200,8232)]
        metrics={}
        for name in ("plain","gated","adaptive"):
            v=np.array([r["metrics"][name]["rmse"] for r in rows])
            metrics[name]={"median_rmse":float(np.median(v)),"p90_rmse":float(np.quantile(v,.9)),
                           "median_ellipse_coverage":float(np.median([r["metrics"][name]["coverage"] for r in rows]))}
        report["conditions"][kind]={"summary":metrics,"trials":rows}
        print(kind,metrics,flush=True)
    (ROOT/"benchmarks/adaptive.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
