"""보정 신경망 학습 데이터 1 (train 음성만): 모델 3개의 출력을 따로 저장. 먼저 scripts/train_adaptive_filter.py mix 를 실행해야 합니다.

  python scripts/corrector/make_data1.py
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import numpy as np, pandas as pd, torch
from infer import SUBMISSION, load_model
from src.audio import read_wav
from src.data import PairedSpeech, load_noise_dirs

O=ROOT/"runs/corrector"; O.mkdir(parents=True,exist_ok=True); D=torch.device("cuda")
ms=[load_model(str(ROOT/"weights"/n),D)[0] for n,_ in SUBMISSION]


def run(x):
    with torch.inference_mode():
        w=torch.from_numpy(np.ascontiguousarray(x,np.float32))[None].to(D); return np.stack([m.enhance(w)[0].float().cpu().numpy() for m in ms])


def data():
    s=PairedSpeech(ROOT,"train"); w=s.waveforms
    ext=[c.numpy() for c in load_noise_dirs([ROOT/"external"/d for d in ("musan_split/train","babble_train","babble_ko_train","esc50_train")],3.0)]
    N=len(w); X=np.lib.format.open_memmap(O/"noisy.npy","w+",np.float32,(4*N,48000)); Y=np.lib.format.open_memmap(O/"est.npy","w+",np.float32,(4*N,3,48000)); rows=[]
    base=pd.read_csv(ROOT/"runs/adapt/meta.csv").set_index("clean_path")
    for st in range(4):
        rng=np.random.default_rng(100+st)
        for i,r in enumerate(s.manifest.itertuples(index=False)):
            c=w[i,1]
            if st==0: b=base.loc[r.clean_path]; y=read_wav(ROOT/"runs/adapt/noisy"/b.file); snr=b.snr   # 기존 데이터와 같은 혼합
            else:
                for _ in range(30):
                    if rng.random()<.5: x=ext[rng.integers(len(ext))]; k=rng.integers(len(x)-48000+1); z=x[k:k+48000]
                    else: j=rng.integers(N); z=np.roll(w[j,0]-w[j,1],int(rng.integers(48000)))
                    if (z**2).mean()>1e-8: break
                snr=float(rng.uniform(-2,17)); y=c+z*np.sqrt((c**2).mean()/((z**2).mean()*10**(snr/10))); y=y*min(1,.99/np.abs(y).max())
            q=st*N+i; X[q]=y; Y[q]=run(y); rows.append((r.segment_id.split("_")[0],r.clean_path,st,snr))
            if q%200==0: print("data",q,flush=True)
        X.flush(); Y.flush(); pd.DataFrame(rows,columns=["spk","clean_path","set","snr"]).to_csv(O/"meta.csv",index=False); print("set 끝",st,flush=True)


if __name__=="__main__":
    data()
