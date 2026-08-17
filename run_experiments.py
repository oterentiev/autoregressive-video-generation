#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, math, random
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn, Tensor
from torch.utils.data import Dataset, DataLoader

@dataclass
class Config:
    image_size:int=32; square_size:int=6; sequence_length:int=12
    train_samples:int=192; val_samples:int=64; batch_size:int=16
    epochs:int=4; lr:float=1e-3; hidden:int=32; teacher_forcing:float=0.8
    sigma:float=0.1; seeds:tuple=(11,22,33)

def seed_all(s:int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

class MovingSquare(Dataset):
    def __init__(self,n,cfg,seed): self.n=n; self.cfg=cfg; self.seed=seed
    def __len__(self): return self.n
    def __getitem__(self,i):
        r=np.random.default_rng(self.seed+i); H=self.cfg.image_size; S=self.cfg.square_size
        x=int(r.integers(0,H-S)); y=int(r.integers(0,H-S)); vx=int(r.choice([-2,-1,1,2])); vy=int(r.choice([-2,-1,1,2])); x0,y0=x,y
        z=np.zeros((self.cfg.sequence_length,1,H,H),np.float32)
        for t in range(self.cfg.sequence_length):
            z[t,0,y:y+S,x:x+S]=0.8+0.2*math.sin(2*math.pi*t/8)
            x+=vx; y+=vy
            if x<0: x=-x; vx=-vx
            if x>H-S: x=2*(H-S)-x; vx=-vx
            if y<0: y=-y; vy=-vy
            if y>H-S: y=2*(H-S)-y; vy=-vy
        c=np.array([vx/2,vy/2,x0/(H-S),y0/(H-S)],np.float32)
        return torch.from_numpy(z),torch.from_numpy(c)

class ConvGRUCell(nn.Module):
    def __init__(self,cin,h):
        super().__init__(); self.h=h; self.g=nn.Conv2d(cin+h,2*h,3,padding=1); self.n=nn.Conv2d(cin+h,h,3,padding=1)
    def forward(self,x,h):
        r,z=torch.sigmoid(self.g(torch.cat([x,h],1))).chunk(2,1)
        n=torch.tanh(self.n(torch.cat([x,r*h],1)))
        return (1-z)*h+z*n

class ConvLSTMCell(nn.Module):
    def __init__(self,cin,h):
        super().__init__(); self.h=h; self.g=nn.Conv2d(cin+h,4*h,3,padding=1)
    def forward(self,x,h,c):
        i,f,o,g=self.g(torch.cat([x,h],1)).chunk(4,1); i,f,o=torch.sigmoid(i),torch.sigmoid(f),torch.sigmoid(o); g=torch.tanh(g)
        c=f*c+i*g; h=o*torch.tanh(c); return h,c

class STLSTMCell(nn.Module):
    """Compact PredRNN-style unit with temporal cell C and spatiotemporal memory M."""
    def __init__(self,cin,h):
        super().__init__(); self.h=h
        self.temporal=nn.Conv2d(cin+h,4*h,3,padding=1)
        self.memory=nn.Conv2d(cin+h,3*h,3,padding=1)
        self.out=nn.Conv2d(cin+2*h,h,3,padding=1)
        self.fuse=nn.Conv2d(2*h,h,1)
    def forward(self,x,h,c,m):
        i,f,g,o=self.temporal(torch.cat([x,h],1)).chunk(4,1)
        c=torch.sigmoid(f)*c+torch.sigmoid(i)*torch.tanh(g)
        im,fm,gm=self.memory(torch.cat([x,m],1)).chunk(3,1)
        m=torch.sigmoid(fm)*m+torch.sigmoid(im)*torch.tanh(gm)
        o=torch.sigmoid(o+self.out(torch.cat([x,c,m],1)))
        h=o*torch.tanh(self.fuse(torch.cat([c,m],1)))
        return h,c,m

class VideoModel(nn.Module):
    def __init__(self,kind='convgru',hidden=32,conditional=True):
        super().__init__(); self.kind=kind; self.hidden=hidden; self.conditional=conditional; f=hidden//2
        self.enc=nn.Sequential(nn.Conv2d(1,f,5,padding=2),nn.ReLU(),nn.Conv2d(f,f,3,padding=1),nn.ReLU())
        self.cond=nn.Sequential(nn.Linear(4,f),nn.Tanh())
        cin=f+(f if conditional else 0)
        self.cell={'convgru':ConvGRUCell,'convlstm':ConvLSTMCell,'predrnn':STLSTMCell}[kind](cin,hidden)
        self.dec=nn.Sequential(nn.Conv2d(hidden,f,3,padding=1),nn.ReLU(),nn.Conv2d(f,1,3,padding=1),nn.Sigmoid())
    def init(self,b,H,W,dev):
        z=torch.zeros(b,self.hidden,H,W,device=dev)
        return (z,z.clone(),z.clone())
    def step(self,x,cond,state):
        f=self.enc(x)
        if self.conditional:
            q=self.cond(cond)[:,:,None,None].expand(-1,-1,x.shape[-2],x.shape[-1]); f=torch.cat([f,q],1)
        h,c,m=state
        if self.kind=='convgru': h=self.cell(f,h)
        elif self.kind=='convlstm': h,c=self.cell(f,h,c)
        else: h,c,m=self.cell(f,h,c,m)
        return self.dec(h),(h,c,m)

def rollout(model,seq,cond,tf,sigma):
    B,T,_,H,W=seq.shape; state=model.init(B,H,W,seq.device); prev=seq[:,0]; preds=[prev]; losses=[]
    for t in range(1,T):
        p,state=model.step(prev,cond,state); preds.append(p)
        losses.append((((seq[:,t]-p)**2)/(2*sigma*sigma)).mean())
        prev=seq[:,t] if (tf>0 and torch.rand((),device=seq.device).item()<tf) else p
    return torch.stack(preds,1),torch.stack(losses).mean()

def metrics(pred,true):
    e=torch.abs(pred[:,1:]-true[:,1:]); mae=e.mean().item(); mse=((pred[:,1:]-true[:,1:])**2).mean().item()
    psnr=10*math.log10(1.0/max(mse,1e-12))
    # global SSIM approximation per batch/time
    x=true[:,1:].flatten(2); y=pred[:,1:].flatten(2); C1=0.01**2; C2=0.03**2
    mux=x.mean(-1); muy=y.mean(-1); vx=x.var(-1,unbiased=False); vy=y.var(-1,unbiased=False); cov=((x-mux[...,None])*(y-muy[...,None])).mean(-1)
    ssim=(((2*mux*muy+C1)*(2*cov+C2))/((mux*mux+muy*muy+C1)*(vx+vy+C2))).mean().item()
    step=e.mean((0,2,3,4)).cpu().numpy(); cum=np.cumsum(step); return mae,mse,psnr,ssim,float(cum[-1]),step,cum

def train_eval(kind,cfg,seed,hidden=None,tf=None,conditional=True,outdir=None):
    seed_all(seed); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); hidden=hidden or cfg.hidden; tf=cfg.teacher_forcing if tf is None else tf
    tr=DataLoader(MovingSquare(cfg.train_samples,cfg,seed),cfg.batch_size,shuffle=True); va=DataLoader(MovingSquare(cfg.val_samples,cfg,seed+10000),cfg.batch_size)
    model=VideoModel(kind,hidden,conditional).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=1e-5)
    for _ in range(cfg.epochs):
        model.train()
        for seq,c in tr:
            seq,c=seq.to(dev),c.to(dev); opt.zero_grad(); _,loss=rollout(model,seq,c,tf,cfg.sigma); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
    model.eval(); vals=[]; allstep=[]; allcum=[]
    with torch.no_grad():
        for seq,c in va:
            seq,c=seq.to(dev),c.to(dev); pred,nll=rollout(model,seq,c,0.0,cfg.sigma); mae,mse,psnr,ssim,eps,step,cum=metrics(pred,seq); vals.append([nll.item(),mae,mse,psnr,ssim,eps]); allstep.append(step); allcum.append(cum)
    a=np.array(vals).mean(0)
    return dict(model=kind,seed=seed,hidden=hidden,teacher_forcing=tf,conditional=conditional,nll=a[0],mae=a[1],mse=a[2],psnr=a[3],ssim=a[4],epsilon_T=a[5]), np.mean(allstep,0),np.mean(allcum,0)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default='results'); ap.add_argument('--quick',action='store_true'); args=ap.parse_args()
    cfg=Config();
    if args.quick: cfg.epochs=1; cfg.train_samples=24; cfg.val_samples=8; cfg.batch_size=8; cfg.image_size=16; cfg.square_size=4; cfg.sequence_length=6; cfg.hidden=8; cfg.seeds=(11,22)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; curves={}
    for kind in ['convgru','convlstm','predrnn']:
        for s in cfg.seeds:
            r,st,cu=train_eval(kind,cfg,s); rows.append(r); curves[f'{kind}_{s}']=(st,cu)
    # ablations only proposed ConvGRU, one seed each for tractability
    for tf in [0.0,0.8]: rows.append(train_eval('convgru',cfg,cfg.seeds[0],tf=tf)[0] | {'ablation':'teacher_forcing'})
    for h in [8,16]: rows.append(train_eval('convgru',cfg,cfg.seeds[0],hidden=h)[0] | {'ablation':'hidden'})
    for cond in [False,True]: rows.append(train_eval('convgru',cfg,cfg.seeds[0],conditional=cond)[0] | {'ablation':'conditioning'})
    df=pd.DataFrame(rows); df.to_csv(out/'raw_results.csv',index=False)
    base=df[df.get('ablation').isna()] if 'ablation' in df else df
    summary=base.groupby('model')[['nll','mae','mse','psnr','ssim','epsilon_T']].agg(['mean','std'])
    summary.to_csv(out/'model_summary.csv')
    # paired tests by seed against ConvGRU
    from scipy.stats import ttest_rel, wilcoxon
    tests=[]
    for other in ['convlstm','predrnn']:
        for metric in ['mae','psnr','ssim','epsilon_T']:
            a=base[base.model=='convgru'].sort_values('seed')[metric].to_numpy(); b=base[base.model==other].sort_values('seed')[metric].to_numpy()
            t,p=ttest_rel(a,b); 
            try: w,pw=wilcoxon(a,b)
            except ValueError: w,pw=np.nan,np.nan
            tests.append(dict(comparison=f'convgru_vs_{other}',metric=metric,t_stat=t,p_ttest=p,w_stat=w,p_wilcoxon=pw))
    pd.DataFrame(tests).to_csv(out/'statistical_tests.csv',index=False)
    np.savez(out/'error_curves.npz',**{k+'_step':v[0] for k,v in curves.items()},**{k+'_cum':v[1] for k,v in curves.items()})
    with open(out/'config.json','w') as f: json.dump(asdict(cfg),f,indent=2)
    print(summary); print('Saved to',out)
if __name__=='__main__': main()
