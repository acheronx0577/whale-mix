import sys, json, numpy as np, random
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'finetune-r1'))
import hl_common as H
from pathlib import Path
T=H.T
spec=T.spec_from_bundle(Path(os.environ['WHALEMIX_BUNDLE']))
files=json.load(open(os.environ['WHALEMIX_LABELS']))['files']
random.seed(0)
by={}
for f in files: by.setdefault(f['recorder'],[]).append(f)
def seg(f,a,b):
    import soundfile as sf
    with sf.SoundFile(f['path']) as s:
        s.seek(int(a*f['sr'])); x=s.read(int((b-a)*f['sr']),dtype='float32',always_2d=True)[:,0]
    return H.log_spec_np(H.resample_np(x,f['sr'],spec.sample_rate,spec),spec)
out={}
for r,fs in by.items():
    if r=='CINMS18B':
        L=[seg(fs[0],a,a+600) for a in (70000,95000,100000,120000)]
    else:
        L=[seg(f,0,f['dur_s']) for f in random.sample(fs,min(60,len(fs)))]
    L=np.concatenate(L,axis=1)
    out[r]=dict(mean=float(L.mean()),median=float(np.median(L)),std=float(L.std()),per_bin_median=np.median(L,axis=1)[::6].round(1).tolist())
    print(r,{k:(round(v,2) if not isinstance(v,list) else v) for k,v in out[r].items()})
json.dump(out,open('levels.json','w'))
