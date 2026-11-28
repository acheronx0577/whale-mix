import os, sys, json, itertools, numpy as np, argparse
from pathlib import Path
_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent / 'finetune-r1'))
sys.path.insert(0, str(_HERE))
from calib_lib import *
ap=argparse.ArgumentParser(); ap.add_argument("--sdir",default="scores"); ap.add_argument("--subset",action="store_true"); ap.add_argument("--out",default=None)
ap.add_argument("--target",type=float,default=0.7547169811320755)
a=ap.parse_args()
RECS=("CCES_1208791071","HYDBBA106","CINMS18B")
data=load_human(RECS,a.sdir,a.subset)
def logit(p): p=min(max(p,1e-9),1-1e-9); return float(np.log(p/(1-p)))
def sig(z): return float(1/(1+np.exp(-z)))
def pool(rs):
    return dict(truth=sum((data[r]["truth"] for r in rs),[]),preds=sum((data[r]["preds"] for r in rs),[]),rev=sum((data[r]["rev"] for r in rs),[]))
def f1thr(pts): return max(pts,key=lambda q:q["f1"])["threshold"]
def rthr(pts,t):
    el=[q for q in pts if q["recall"]>=t]; return max(el,key=lambda q:q["threshold"])["threshold"] if el else min(q["threshold"] for q in pts)
info={}
for r in RECS:
    o=data[r]; pts,rh=sweep(o["truth"],o["preds"],o["rev"],4096)
    info[r]=dict(pts=pts,n=len(o["truth"]),hours=rh,nf=o["nfiles"],f1=f1thr(pts),r75=rthr(pts,a.target))
    print(f"{r}: files {o['nfiles']} A-calls {len(o['truth'])} reviewed_h {rh:.1f}  best-F1 thr {info[r]['f1']:.4f}  thr@R>=75.5% {info[r]['r75']:.4f} (logit {logit(info[r]['r75']):.2f})",flush=True)
methods={}
def calib(m,rs):
    if m=="pooled_bestF1":
        p=pool(rs); pts,_=sweep(p["truth"],p["preds"],p["rev"],4096); return f1thr(pts)
    if m=="pooled_R75":
        p=pool(rs); pts,_=sweep(p["truth"],p["preds"],p["rev"],4096); return rthr(pts,a.target)
    L=[logit(info[r]["r75"]) for r in rs]
    if m=="macro_mean_R75": return sig(np.mean(L))
    if m=="macro_min_R75": return sig(min(L))
    if m=="macro_median_R75": return sig(np.median(L))
    if m=="macro_mean_bestF1": return sig(np.mean([logit(info[r]["f1"]) for r in rs]))
M=["pooled_bestF1","pooled_R75","macro_mean_R75","macro_min_R75","macro_mean_bestF1"]
rows=[]
print("\nLORO (calibrate on the other recorders, evaluate on held-out recorder; event-level, reviewed-span key)")
for m in M:
    res=[]
    for h in RECS:
        cal=[r for r in RECS if r!=h]; t=calib(m,cal); e=at_threshold(data[h]["truth"],data[h]["preds"],data[h]["rev"],t)
        res.append((h,t,e)); rows.append(dict(method=m,heldout=h,thr=t,**{k:e[k] for k in("P","R","F1","fa_h","tp","fp","n")}))
    print(f"{m:20s} "+"  ".join(f"[{h[:5]} thr {t:.3f} R {e['R']*100:.0f} P {e['P']*100:.0f} F1 {e['F1']*100:.0f} FA/h {e['fa_h']:.2f}]" for h,t,e in res)
          +f"  | meanR {np.mean([e['R'] for _,_,e in res])*100:.1f} MAE(R-75.5) {np.mean([abs(e['R']-a.target) for _,_,e in res])*100:.1f} meanF1 {np.mean([e['F1'] for _,_,e in res])*100:.1f}")
orc=[]
for h in RECS:
    t=info[h]["r75"]; e=at_threshold(data[h]["truth"],data[h]["preds"],data[h]["rev"],t); orc.append(e)
print("oracle per-recorder thr@75%: "+"  ".join(f"[{h[:5]} thr {info[h]['r75']:.3f} R {e['R']*100:.0f} P {e['P']*100:.0f} F1 {e['F1']*100:.0f} FA/h {e['fa_h']:.2f}]" for h,e in zip(RECS,orc)))
print("fixed thresholds on each recorder:")
for t in (0.378,0.30,0.20):
    print("  @%.3f "%t+"  ".join("[%s R %.0f P %.0f FA/h %.2f]"%(h[:5],*(lambda e:(e['R']*100,e['P']*100,e['fa_h']))(at_threshold(data[h]['truth'],data[h]['preds'],data[h]['rev'],t))) for h in RECS))
if a.out: json.dump(dict(info={r:{k:v for k,v in i.items() if k!="pts"} for r,i in info.items()},loro=rows),open(a.out,"w"),indent=1)
