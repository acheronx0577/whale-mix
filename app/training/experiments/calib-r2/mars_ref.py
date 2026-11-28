import sys, numpy as np, soundfile as sf
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'finetune-r1'))
import hl_common as H
from pathlib import Path
T=H.T; spec=T.spec_from_bundle(Path(os.environ['WHALEMIX_BUNDLE']))
WAV=Path(os.environ['WHALEMIX_MARS_WAV_DIR'])
res=[]
for fn in ['MARS-20150728T000000Z-2kHz.wav','MARS-20150729T000000Z-2kHz.wav']:
    f=sf.SoundFile(WAV/fn); sr=f.samplerate
    for h in (1,5,9,13,17,21):
        f.seek(int(h*3600*sr)); x=f.read(int(1800*sr),dtype='float32',always_2d=True)[:,0]
        L=H.log_spec_np(H.resample_np(x,sr,spec.sample_rate,spec),spec)
        m=np.median(L); mad=1.4826*np.median(np.abs(L-m))
        res.append((L.mean(),m,L.std(),mad)); print(fn[5:13],h,'mean %.2f median %.2f std %.2f robust-sd %.2f'%res[-1],flush=True)
r=np.array(res); print('ref mean',r.mean(0).round(2),'range',r.min(0).round(2),r.max(0).round(2))
