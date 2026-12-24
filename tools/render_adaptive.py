"""Render causal estimates and posterior probabilities from a fixed synthetic trial."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess, math
import numpy as np
from PIL import Image,ImageDraw
from render_visual_report import font
from adaptive_benchmark import trial
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"docs"

def main():
    row,obs,truth,plain,gated,adaptive=trial(8200,"maneuver")
    t=adaptive.time
    errors=[np.linalg.norm(x[:,:2]-truth[:,:2],axis=1) for x in (plain.filtered,gated.filtered,adaptive.filtered)]
    ymax=max(.1,float(max(e.max() for e in errors)))
    colors=("#e6aa77","#b1a5e2","#70dfc1")
    def frame(i):
        im=Image.new("RGB",(1440,900),"#101923");d=ImageDraw.Draw(im)
        def txt(x,y,s,size=20,color="#e8f0f5",bold=False):d.text((x,y),str(s),font=font(size,bold),fill=color)
        txt(40,25,"BEGOVIC / ESTIMATION RESEARCH",17,"#8bb3c4",True)
        txt(40,62,"Adaptive state estimation",45,bold=True)
        txt(40,120,"Causal tracking / synthetic maneuver and measurement contamination / seed 8200",21,"#aabdc9")
        def panel(rect,title,ylim,series):
            l,u,r,b=rect
            d.rectangle((l,u,r,b),fill="#142634",outline="#39515e")
            txt(l+15,u+9,title,19,bold=True)
            L,U,R,B=l+70,u+50,r-20,b-35
            for k in range(5):
                y=B-k*(B-U)/4
                d.line((L,y,R,y),fill="#314653")
                txt(l+12,y-11,f"{ylim*k/4:.2g}",15,"#aabdc9")
            def pt(j,v):return (L+(R-L)*float((t[j]-t[0])/(t[-1]-t[0])),B-(B-U)*float(v)/ylim)
            for values,color in series:
                points=[]
                for j in range(i+1):
                    if not np.isfinite(values[j]):
                        if len(points)>1:d.line(points,fill=color,width=3)
                        points=[];continue
                    points.append(pt(j,values[j]))
                if len(points)>1:d.line(points,fill=color,width=3)
            for k in range(5):
                x=L+(R-L)*k/4;txt(x-10,B+8,f"{t[-1]*k/4:.0f}",14,"#aabdc9")
            x,_=pt(i,0);d.line((x,U,x,B),fill="#647781",width=1)
        panel((40,180,1400,490),"Position error / synthetic length units",ymax,list(zip(errors,colors)))
        panel((40,515,1400,785),"Posterior mode and contamination probability",1,[(adaptive.maneuver_probability,"#70dfc1"),(adaptive.outlier_probability,"#e6aa77")])
        for j,(name,color) in enumerate(zip(("Plain KF","Gated KF","Adaptive IMM"),colors)):txt(45+j*285,145,name,17,color,True)
        txt(900,145,f"Sample {i+1} / {len(t)}",17)
        txt(40,798,"Teal: high-process-noise mode   Orange: broad measurement component   Gaps: missing observation",17,"#aabdc9")
        txt(40,843,"Computed synthetic experiment; not physical sensor validation or operational navigation.",18,"#aabdc9")
        return im
    indices=list(range(0,len(t),5))
    if indices[-1]!=len(t)-1:indices.append(len(t)-1)
    with TemporaryDirectory() as td:
        for k,i in enumerate(indices):frame(i).save(Path(td)/f"{k:04d}.png")
        frame(indices[-1]).save(OUT/"adaptive.png")
        base=["ffmpeg","-hide_banner","-loglevel","error","-y","-framerate","8","-i",str(Path(td)/"%04d.png")]
        subprocess.run(base+["-vf","scale=1200:-2","-c:v","libx264","-pix_fmt","yuv420p","-movflags","+faststart",str(OUT/"adaptive.mp4")],check=True)
        subprocess.run(base+["-filter_complex","scale=960:-2,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse","-loop","0",str(OUT/"adaptive.gif")],check=True)
    print("Rendered",len(indices),"computed frames")
if __name__=="__main__":main()
