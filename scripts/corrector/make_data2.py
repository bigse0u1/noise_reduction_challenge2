"""보정 신경망 학습 데이터 2 (train 음성만): 환경음·말소리·사람 소리·WHAM! 잡음 보강.

  python scripts/corrector/make_data2.py
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import os, tempfile
import numpy as np, pandas as pd
from scipy.signal import resample_poly
from make_data1 import O, run
from src.data import PairedSpeech, load_noise_dirs


def train():
    s=PairedSpeech(ROOT,"train"); w=s.waveforms; N=len(w); E=ROOT/"external"
    def ld(d,keep=None):
        t=Path(tempfile.mkdtemp()); [os.symlink(f,t/f.name) for f in sorted((E/d).rglob("*.wav")) if keep is None or keep(f.name)]
        return [c.numpy() for c in load_noise_dirs([t],3.0)]
    hum=("crying_baby","sneezing","coughing","laughing","snoring","breathing","clapping"); ih=lambda n:n.startswith(hum)
    G=[(.22,ld("musan_split/train")),(.16,ld("esc50_train",lambda n:not ih(n))),(.14,ld("esc50_train",ih)),(.08,ld("babble_train")),(.10,ld("babble_ko_train")),(.15,ld("wham_train"))]; print([len(g) for _,g in G],flush=True)
    p=np.array([a for a,_ in G]+[.15]); p/=p.sum(); X=np.lib.format.open_memmap(O/"noisy2.npy","w+",np.float32,(4*N,48000)); Y=np.lib.format.open_memmap(O/"est2.npy","w+",np.float32,(4*N,3,48000)); rows=[]; rng=np.random.default_rng(777)
    def nz():
        for _ in range(50):
            g=rng.choice(len(p),p=p)
            if g==len(G): j=rng.integers(N); z=np.roll(w[j,0]-w[j,1],int(rng.integers(48000)))
            else:
                x=G[g][1][rng.integers(len(G[g][1]))]; n=min(len(x),60000); k=rng.integers(len(x)-n+1); z=x[k:k+n]
                if rng.random()<.5: u=int(rng.integers(17,24)); z=resample_poly(z,u,20)     # 속도·높이를 바꿔 같은 녹음도 다르게
                z=z[:48000] if len(z)>=48000 else np.pad(z,(0,48000-len(z)),mode="wrap")
            if (z**2).mean()>1e-8: return z/np.sqrt((z**2).mean())
    for q in range(4*N):
        r=s.manifest.iloc[q%N]; c=w[q%N,1]; z=nz()
        if rng.random()<.2: z=z+10**(-rng.uniform(0,12)/20)*nz()
        snr=float(rng.uniform(-3,17)); y=c+z/np.sqrt((z**2).mean())*np.sqrt((c**2).mean()/10**(snr/10)); y=y*min(1,.99/np.abs(y).max()); X[q]=y; Y[q]=run(y); rows.append((r.segment_id.split("_")[0],r.clean_path,10+q//N,snr))
        if q%500==0: print("train2",q,flush=True)
    X.flush(); Y.flush(); pd.DataFrame(rows,columns=["spk","clean_path","set","snr"]).to_csv(O/"meta2.csv",index=False)


if __name__=="__main__":
    train()
