import argparse
import csv
import json
import io
from pathlib import Path
import sys
import numpy as np

from .filter import Observation, estimate, smooth
from .experiment import benchmark, PRIOR_MEAN, PRIOR_COV, INTENSITY


def read_csv(path):
    if path.stat().st_size > 32_000_000:
        raise ValueError("CSV exceeds 32 MB")
    with path.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream,strict=True)
        if reader.fieldnames != ["time","x","y","variance"]:
            raise ValueError("expected time,x,y,variance columns")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError("invalid row width")
            missing=row["x"]=="" and row["y"]==""
            if not missing and (row["x"]=="" or row["y"]==""):
                raise ValueError("partial observations not supported")
            yield Observation(float(row["time"]),None if missing else (float(row["x"]),float(row["y"])),float(row["variance"]))


def state_csv(rows, smoothed=False):
    state_keys = ["x","y","vx","vy"]
    header = ["time","accepted","nis"] + state_keys + ["var_"+k for k in state_keys]
    if smoothed:
        header += ["smooth_"+k for k in state_keys] + ["smooth_var_"+k for k in state_keys]
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        values = [row["time"],int(row["accepted"]),row["nis"]] + row["state"] + [row["covariance"][i][i] for i in range(4)]
        if smoothed:
            values += row["smoothed"] + [row["smoothed_covariance"][i][i] for i in range(4)]
        writer.writerow(values)
    return stream.getvalue()


def main(argv=None):
    p=argparse.ArgumentParser(description="Offline planar estimation")
    sub=p.add_subparsers(dest="command",required=True)
    b=sub.add_parser("benchmark")
    b.add_argument("--trials",type=int,default=64)
    b.add_argument("--samples",type=int,default=240)
    b.add_argument("--seed",type=int,default=2026)
    b.add_argument("--clean",action="store_true")
    f=sub.add_parser("fit")
    f.add_argument("csv",type=Path)
    f.add_argument("--initial",type=float,nargs=4,required=True,metavar=("X","Y","VX","VY"))
    f.add_argument("--prior-variance",type=float,nargs=4,required=True)
    f.add_argument("--intensity",type=float,required=True)
    f.add_argument("--gate",type=float)
    f.add_argument("--smooth",action="store_true")
    f.add_argument("--format",choices=("json","csv"),default="json",help="CSV exports estimated states and marginal variances")
    for a in (b,f):
        a.add_argument("--output",type=Path)
    args=p.parse_args(argv)
    try:
        if args.command=="benchmark":
            report=benchmark(args.trials,args.samples,args.seed,not args.clean)
        else:
            h=estimate(read_csv(args.csv),args.initial,np.diag(args.prior_variance),args.intensity,args.gate)
            xs,ps=smooth(h,args.intensity) if args.smooth else (None,None)
            rows=[]
            for i,t in enumerate(h.time):
                row={"time":float(t),"state":h.filtered[i].tolist(),"covariance":h.covariance[i].tolist(),
                     "accepted":bool(h.accepted[i]),"nis":None if np.isnan(h.nis[i]) else float(h.nis[i])}
                if xs is not None:row.update(smoothed=xs[i].tolist(),smoothed_covariance=ps[i].tolist())
                rows.append(row)
            report={"schema":1,"intensity":args.intensity,"gate":args.gate,"samples":rows}
        if args.command == "fit" and args.format == "csv":
            encoded = state_csv(report["samples"], args.smooth)
        else:
            encoded=json.dumps(report,indent=2,allow_nan=False)+"\n"
        if args.output:
            with args.output.open("x",encoding="utf-8",newline="\n") as stream:stream.write(encoded)
        else:print(encoded,end="")
        return 0
    except (ValueError,TypeError,OSError,OverflowError,np.linalg.LinAlgError,csv.Error) as exc:
        print(f"planar-estimation: {exc}",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
