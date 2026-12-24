"""Generate a real result chart and CSV from a reproducible synthetic replay."""
from pathlib import Path
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from planar_estimation.experiment import run_trial
from planar_estimation.filter import estimate

def main():
    report, observations, truth, plain, gated, smoothed = run_trial(2026,240,True)
    out = ROOT/"examples"
    with (out/"noisy-replay.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["time","x","y","variance"])
        for sample in observations:
            writer.writerow([sample.time,*(sample.position if sample.position is not None else ("","")),sample.variance])
    # The same replay is used for all estimates. Truth is generated, not measured.
    points = np.vstack([truth[:,:2],plain.filtered[:,:2],smoothed[:,:2],gated.filtered[:,:2]])
    low,high = points.min(axis=0),points.max(axis=0)
    span=np.maximum(high-low,1e-9)
    scale=min(724/span[0],316/span[1])
    mid=(low+high)/2
    def pos(x,y):
        return 450+(x-mid[0])*scale,253-(y-mid[1])*scale
    def trace(a,color,width,dash=""):
        coords=" ".join(f"{x:.2f},{y:.2f}" for x,y in (pos(*p) for p in a[:,:2]))
        return f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="{width}" {dash}/>'
    items=['<svg xmlns="http://www.w3.org/2000/svg" width="900" height="530" viewBox="0 0 900 530" role="img" aria-labelledby="title desc">',
           '<title id="title">Synthetic trajectory replay</title><desc id="desc">Position estimates from the same noisy simulated trajectory. No measured robot data.</desc>',
           '<rect width="900" height="530" fill="#fff"/>',
           '<g font-family="Arial, sans-serif" fill="#202428">',
           '<text x="28" y="33" font-size="20" font-weight="bold">Noisy position replay</text>',
           '<text x="28" y="54" font-size="13" fill="#555">Synthetic trajectory, seed 2026, 240 observations. Equal spatial scale.</text>']
    for i in range(5):
        x=88+i*181;y=95+i*79
        items.append(f'<path d="M{x} 95V411 M88 {y}H812" stroke="#e5e7eb" stroke-width="1"/>')
    items.append('<rect x="88" y="95" width="724" height="316" fill="none" stroke="#8b949a"/>')
    items.append('<text x="450" y="446" text-anchor="middle" font-size="12">x (synthetic length units)</text><text x="19" y="253" transform="rotate(-90 19 253)" text-anchor="middle" font-size="12">y (synthetic length units)</text>')
    for i in range(5):
        x=88+i*181;y=95+i*79
        items.append(f'<text x="{x}" y="424" text-anchor="middle" font-size="10">{mid[0]+(x-450)/scale:.1f}</text><text x="82" y="{y+3}" text-anchor="end" font-size="10">{mid[1]-(y-253)/scale:.1f}</text>')
    items.append(trace(plain.filtered,"#9b9ea3",1.1))
    items.append(trace(gated.filtered,"#ba612c",1.5))
    items.append(trace(smoothed,"#156782",2.2))
    items.append(trace(truth,"#252a2e",1.2,'stroke-dasharray="5 4"'))
    legend=[("Truth","#252a2e"),("Ungated filter","#9b9ea3"),("Gated filter","#ba612c"),("Offline smoother","#156782")]
    for i,(name,color) in enumerate(legend):
        x=30+i*216
        items.append(f'<path d="M{x} 468h23" stroke="{color}" stroke-width="3"/><text x="{x+29}" y="472" font-size="12">{name}</text>')
    items.append(f'<text x="30" y="503" font-size="12" fill="#555">Position RMSE (this run): ungated {report["plain_position_rmse"]:.2f} | gated {report["gated_position_rmse"]:.2f} | smoother {report["smoothed_position_rmse"]:.2f}</text></g></svg>')
    (ROOT/"docs"/"replay.svg").write_text("\n".join(items),encoding="utf-8")
    print("Replay CSV and measured synthetic result chart generated.")
if __name__=="__main__":main()
