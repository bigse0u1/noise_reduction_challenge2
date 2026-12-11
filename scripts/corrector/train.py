"""세밀한 보정 신경망(src/corrector.py) 학습. train 음성만 사용합니다.

PESQ는 미분할 수 없어, 직접 만든 PESQ 예측기(Bark 음량 그림 + CNN)를 실제 PESQ 점수로 매 스텝 교정하면서
예측기의 기울기로 보정 신경망을 학습합니다(MetricGAN 계열). train 화자 28명 학습, 7명 확인.

  python scripts/train_adaptive_filter.py mix
  python scripts/corrector/make_data1.py && python scripts/corrector/make_data2.py
  python scripts/corrector/train.py c1 --one --ep 18 --warm 800
  python scripts/corrector/train.py c2 --ep 9 --warm 100 --init c1
  python scripts/corrector/train.py c3 --ch 64 --nb 4 --b 4 --ep 7 --warm 800 --seed 1
  python scripts/corrector/train.py --pack c1 c2 c3 c3best      # → runs/corrector/corrector.pt (제출: weights/corrector.pt)
"""
import os; os.environ["OMP_NUM_THREADS"]=os.environ["OPENBLAS_NUM_THREADS"]="1"
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
import argparse, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch, torch.nn.functional as Fn
from pesq import pesq
from torch import nn
from src.audio import read_wav
from src.corrector import CorrectionNet, compress, stft
from src.postfilter import eq_weight_torch

O=ROOT/"runs/corrector"; D="cuda"


def pack(names):
    nets=[]
    for n in names:
        k=torch.load(O/f"{n}.pt",weights_only=False,map_location="cpu"); nets.append({"cfg":list(k["cfg"]),"state_dict":k["net"]})
    torch.save({"nets":nets},O/"corrector.pt")


# PESQ 예측기: 공개된 심리음향 식(Bark 척도, 음량 ∝ 세기^0.23)으로 만든 그림 + CNN. PESQ 소프트웨어를 옮긴 것이 아님
def bark(n=512,bands=48):
    f=np.fft.rfftfreq(n,1/16000); z=13*np.arctan(.00076*f)+3.5*np.arctan((f/7500)**2); c=np.linspace(z[1],z[-1],bands); w=c[1]-c[0]
    m=np.maximum(0,1-np.abs(z[None]-c[:,None])/w); m[:,0]=0; return torch.tensor(m/np.maximum(m.sum(1,keepdims=True),1e-6),dtype=torch.float32)
class Pred(nn.Module):
    def __init__(s,c=64):
        super().__init__(); s.register_buffer("B",bark()); s.fl=nn.Parameter(torch.full((48,1),-9.))
        N=lambda k:nn.GroupNorm(4,k); L=[]; k=8
        for d in (1,1,2,4,1): L+=[nn.Conv2d(k,c,(5,3),padding=(2,d),dilation=(1,d)),N(c),nn.SiLU()]; k=c
        s.n=nn.Sequential(*L); s.v=nn.Conv1d(c*2,c,1); s.h=nn.Sequential(nn.Linear(c*3,c),nn.SiLU(),nn.Linear(c,1))
    def forward(s,y,c):
        P=lambda x:torch.einsum("bf,nft->nbt",s.B,(lambda S:S.real**2+S.imag**2)(stft(x/x.pow(2).mean(1,keepdim=True).clamp_min(1e-10).sqrt(),512,256)))+1e-8
        p,q=P(y),P(c)                        # 복원, 정답
        a=p/q.mean(2,keepdim=True)*0+q; eq=(p.mean(2,keepdim=True)/q.mean(2,keepdim=True)).clamp(1e-2,1e2); a=q*eq   # 정답을 복원음의 평균 음색에 맞춤
        a=a*(p.mean((1,2),keepdim=True)/a.mean((1,2),keepdim=True))
        g=((a.sum(1,keepdim=True)+1e-2)/(p.sum(1,keepdim=True)+1e-2)).clamp(1e-3,10); g=torch.exp(Fn.avg_pool1d(torch.log(g),3,1,1)); b=p*g
        fl=torch.exp(s.fl); Z=lambda v:((v+fl)**.23-fl**.23)
        la,lb,lp=Z(a),Z(b),Z(p); d=lb-la
        h=torch.stack([la,lb,lp,d,d.abs(),Fn.relu(d),torch.log(a+1e-5)/5,torch.log(b+1e-5)/5],1)
        with torch.autocast("cuda",torch.bfloat16):
            u=s.n(h)
        u=u.float(); u=torch.cat([u.mean(2),u.amax(2)],1); u=Fn.silu(s.v(u)); k=Fn.softplus(u)
        u=torch.cat([u.mean(2),(k**2).mean(2).sqrt(),(k**4).mean(2)**.25],1); return 2.8+s.h(u)[:,0]
def smooth(y,sd):     # 무작위로 부드럽게 변하는 시간-주파수 이득
    S=stft(y); B=len(y); n=torch.randn(B,1,np.random.choice([8,24,64]),np.random.choice([8,24,64]),device=y.device)*sd
    g=Fn.interpolate(n,S.shape[1:],mode="bilinear")[:,0]; return torch.istft(S*torch.exp(g),512,128,window=torch.hann_window(512,device=y.device),length=y.shape[1])
def jit(y,sd):
    S=stft(y); S=S*(1+sd*torch.complex(*torch.randn(2,*S.shape,device=y.device))); return torch.istft(S,512,128,window=torch.hann_window(512,device=y.device),length=y.shape[1])
def sup(y,c):
    n=c.pow(2).mean(1,keepdim=True).clamp_min(1e-10).sqrt(); (A,a),(B,b)=compress(stft(y/n)),compress(stft(c/n)); return ((a-b)**2).mean()+.3*((A-B).abs()**2).mean()
class TwoArr:
    def __init__(s,*p): s.a=[np.load(q,mmap_mode="r") for q in p]; s.n=len(s.a[0])
    def __getitem__(s,i): return np.stack([s.a[0][j] if j<s.n else s.a[1][j-s.n] for j in i])
def score(t):
    try: return pesq(16000,C[t[0]],t[1],"wb")
    except Exception: return np.nan
if __name__=="__main__":
    if sys.argv[1:2]==["--pack"]: pack(sys.argv[2:]); sys.exit()
    A=argparse.ArgumentParser(); A.add_argument("name"); A.add_argument("--ep",type=int,default=20); A.add_argument("--b",type=int,default=8); A.add_argument("--lam",type=float,default=1.); A.add_argument("--metric",type=float,default=1.); A.add_argument("--warm",type=int,default=600); A.add_argument("--steps",type=int,default=0); A.add_argument("--init"); A.add_argument("--one",action="store_true",help="데이터 1만 사용"); A.add_argument("--ch",type=int,default=48); A.add_argument("--nb",type=int,default=3); A.add_argument("--seed",type=int,default=0); A=A.parse_args()
    m=pd.read_csv(O/"meta.csv"); u=sorted(m.clean_path.unique()); C=[read_wav(ROOT/p) for p in u]; ci=m.clean_path.map({p:i for i,p in enumerate(u)}).to_numpy()
    m=m if A.one else pd.concat([m,pd.read_csv(O/"meta2.csv")],ignore_index=True); ci=m.clean_path.map({p:i for i,p in enumerate(u)}).to_numpy()
    X=TwoArr(*[O/q for q in ("noisy.npy","noisy2.npy")[:1 if A.one else 2]]); Y=TwoArr(*[O/q for q in ("est.npy","est2.npy")[:1 if A.one else 2]]); sp=sorted(m.spk.unique()); h=m.spk.isin(sp[::5]).to_numpy(); tr=np.flatnonzero(~h); ho=np.flatnonzero(h&(m.set==0).to_numpy())
    pool=Pool(22); torch.manual_seed(A.seed); rng=np.random.default_rng(A.seed); np.random.seed(A.seed)
    net,pr=CorrectionNet(A.ch,A.nb).to(D),Pred().to(D); ema=CorrectionNet(A.ch,A.nb).to(D); ema.load_state_dict(net.state_dict()); oN=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=.01); oP=torch.optim.AdamW(pr.parameters(),5e-4,weight_decay=.01)
    if A.init: k=torch.load(O/f"{A.init}.pt",weights_only=False); net.load_state_dict(k["net"]); ema.load_state_dict(k["net"]); pr.load_state_dict(k["pred"])
    n=len(tr)//A.b; tot=A.steps or A.ep*n; sch=torch.optim.lr_scheduler.LambdaLR(oN,lambda k:min(1,(k+1)/200)*(.5*(1+np.cos(np.pi*min(1,k/tot)))+.02))
    T=lambda a:torch.from_numpy(np.ascontiguousarray(a)).to(D)
    @torch.no_grad()
    def check(N):
        N.eval(); out=[]
        for k in range(0,len(ho),8):
            j=ho[k:k+8]; out+=list(eq_weight_torch(N(T(X[j]),T(Y[j]))).float().cpu().numpy())
        N.train(); v=np.array(pool.map(score,list(zip(ci[ho],out)),chunksize=4)); return np.nanmean(v),v
    print("params",sum(p.numel() for p in net.parameters()),sum(p.numel() for p in pr.parameters()),"시작",round(check(net)[0],4),flush=True)
    st=-A.warm; best=0; t0=time.time(); acc=[]
    while st<tot:
        for k in range(n):
            i=np.sort(rng.choice(tr,A.b,replace=False)) if k==0 else np.sort(z[k*A.b:(k+1)*A.b]) if k>0 else None
            if k==0: z=rng.permutation(tr)
            x,e=T(X[i]),T(Y[i]); c=T(np.stack([C[q] for q in ci[i]]))
            pre=net(x,e); y=eq_weight_torch(pre); ce=eq_weight_torch(c)
            with torch.no_grad():
                y0=y.detach(); V=[y0]
                for q in rng.choice(6,3,replace=False):
                    V.append({0:lambda:smooth(y0,rng.uniform(.05,.4)),1:lambda:smooth(y0,rng.uniform(.05,.4)),2:lambda:jit(y0,rng.uniform(.02,.25)),3:lambda:y0+rng.uniform(.05,.6)*(ce-y0),
                              4:lambda:y0+rng.uniform(-.3,.5)*(eq_weight_torch(e[:,rng.integers(3)])-y0),5:lambda:y0+rng.uniform(-.1,.2)*(eq_weight_torch(x)-y0)}[int(q)]())
                V=torch.stack(V,1); vn=V.float().cpu().numpy()
            fut=pool.map_async(score,[(ci[i[a]],vn[a,q]) for a in range(A.b) for q in range(4)],chunksize=2)
            if st>=0:
                for p in pr.parameters(): p.requires_grad_(False)
                loss=A.lam*sup(y,ce)
                if A.metric: loss=loss-A.metric*pr(y,c).mean()
                oN.zero_grad(); loss.backward(); gn=nn.utils.clip_grad_norm_(net.parameters(),1.)
                if torch.isfinite(gn): oN.step()
                sch.step()
                for p in pr.parameters(): p.requires_grad_(True)
                with torch.no_grad():
                    dk=min(.998,(st+1)/(st+10))
                    for a,b in zip(ema.parameters(),net.parameters()): a.lerp_(b,1-dk)
            g=np.array(fut.get()).reshape(A.b,4); ok=T(np.isfinite(g).all(1)); G=T(np.nan_to_num(g,nan=1.).astype(np.float32))
            F=pr(V.reshape(-1,V.shape[-1]),c.repeat_interleave(4,0)).view(A.b,4); dF,dG=F[:,1:]-F[:,:1],G[:,1:]-G[:,:1]
            lp=((F-G)**2)[ok].mean()+5*Fn.smooth_l1_loss(dF[ok],dG[ok],beta=.05); oP.zero_grad(); lp.backward(); nn.utils.clip_grad_norm_(pr.parameters(),1.); oP.step()
            with torch.no_grad(): acc.append((float((F[:,0]-G[:,0]).abs().mean()),float(((dF*dG)>0).float().mean()),float(G[:,0].mean())))
            st+=1
            if st>0 and st%250==0 or st==0:
                s,v=check(ema); a=np.mean(acc,0); acc=[]; print(f"{A.name} {st}/{tot} 확인 {s:.4f} | 예측 오차 {a[0]:.3f} 방향 {a[1]:.3f} 학습점수 {a[2]:.3f} {time.time()-t0:.0f}s",flush=True)
                nb=s>best
                if nb: best=s; np.save(O/f"{A.name}_hold.npy",v)
                torch.save({"net":ema.state_dict(),"pred":pr.state_dict(),"step":st,"score":float(s),"cfg":(A.ch,A.nb)},O/f"{A.name}.pt")
                if nb: torch.save({"net":ema.state_dict(),"step":st,"score":float(s),"cfg":(A.ch,A.nb)},O/f"{A.name}best.pt")
            if st>=tot: break
