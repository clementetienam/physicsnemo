# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Clement Etienam
"""Forecast of new rocks with the trained networks and the correction: states at ten report steps, rates of every well at all of them.

No simulator file is read.  Run it through run.py."""
import os,sys,time,pickle
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR",os.path.expanduser("~/.cache/nvrs_fast_solver"))   # compiled GPU code, kept between runs
import train_equations as Q
from train_equations import *
import equation_loss as res
from balance import bal,per_rock
import fast_balance as lean2
lean2.install(bool(int(os.environ.get("COMPILE_NETS","0"))))
import correction as tr2,kernels
kernels.install()
from step import Stepper
if not NONET:
    NET.load_state_dict(torch.load(os.environ['CK'],map_location=dev,weights_only=False)['n'])
NET.eval()
OUT=os.environ.get('OUT','')
if OUT:
    os.makedirs(OUT,exist_ok=True)
NET[3].forward=lambda I: torch.zeros(I.shape[0],1,*I.shape[2:],device=I.device)


def leftover(R,x,y,n):
    """what the three balances leave over after a step, summed over the cells without sign, as a share of the fluid in place; the worst rock and fluid"""
    tr2.MO[:]=['last']
    Q.equation_loss(R,x,y[:4],n,'')
    tr2.MO[:]=['all']
    r,_q,_qd,_D,_g,A0,dt=R.last
    return max(float((per_rock(R,v.abs())*dt/per_rock(R,a)).max()) for v,a in zip(r,A0))


def forget(R):
    """parts of the pressure system kept from a step of another length"""
    R.S_=None
    if getattr(R,'GR',None) and 'g' in R.GR:
        R.GR['g'].pop('C',None)


def controlled(R,x,n,dt):
    """report step n in as many steps as its balances need: a step that leaves over more than M.step_tol is repeated shorter.  Returns the state and the length to go on with"""
    a,b=days[n],days[n+1]
    t=a
    try:
        while True:
            whole=dt>=(b-t)*(1-1e-9)
            days[n],days[n+1]=t,b if whole else (t+dt if t+2*dt<=b else (t+b)/2)
            h=days[n+1]-days[n]
            forget(R)
            y=tr2.loop3(R,x,(*x[:4],1-x[1]-x[2]),n)
            e=leftover(R,x,y,n)
            ok=e==e and e<=M.step_tol
            if not ok and h>M.step_min*1.001:
                dt=max(M.step_min,h*max(.2,min(.7,.8*(M.step_tol/e)**.5)) if e==e else h*.2)
                continue
            R.steps=getattr(R,'steps',0)+1
            R.forced=getattr(R,'forced',0)+(not ok)
            t=days[n+1]
            grown=h*min(2.,max(1.,.9*(M.step_tol/max(e,1e-30))**.5)) if ok else h
            dt=max(grown,dt) if whole and ok else grown
            if whole:
                return y,dt,x
            x=nxt(x,y)
    finally:
        days[n],days[n+1]=a,b


@torch.no_grad()
def walk(folders,last=M.steps,keep=L[1:]):
    """the rocks in these folders through the report steps: states after the steps in `keep` (on the GPU), rates at every step"""
    t0=time.time()
    R=Batch([RockData(f) for f in folders])
    prep(R)
    F.a=R.Fa
    x=start(R)
    S=None if M.step_tol else Stepper(R)
    P=[]
    RT=[]
    torch.cuda.synchronize()
    t1=time.time()
    dt=1.
    guess=not NONET and not M.step_tol
    every=os.environ.get('NET_STEPS','shown')=='all'        # else the networks run at the report steps in L, the correction at all of them
    for n in range(last):
        y=None
        if M.step_tol:
            y,dt,x=controlled(R,x,n,dt)
        for k in range(int(os.environ.get("NPASS",1)) if guess and (every or n+1 in L) else 0):
            y=Q.step(R,x,n,y,k)[0]
        if S:
            y,o=S(x,n,y)
            RT.append([R.w[n][4],R.w[n][3][:,4],o[2],o[1],o[3],o[0],R.w[n][3][:,10]] if o is not None else None)
            x=nxt(x,y)
            if n+1 in keep:
                P.append([v.clone() for v in y[:3]])
            continue
        h=(torch.maximum(x[4][0],y[2]),torch.minimum(x[4][1],y[1]+y[2]),x[4][2])
        G_=lean2.geo(R)
        c_,wl_,wi_,Q_,wr_=R.w[n]
        ob=None
        if len(Q_):
            qq,_a,_d,_u,_h,pr_=lean2.core(G_,*y[:4],*h)
            res.W.c[0]=(c_,wl_,wi_,Q_)
            ob=(lean2.sinks_ if len(Q_)>1 else res._sinks)(0,G_,F,y[0],qq,pr_[:,wr_])[1]
        RT.append([v.clone() for v in (R.w[n][4],R.w[n][3][:,4],ob[2],ob[1],ob[3],ob[0],R.w[n][3][:,10])] if len(R.w[n][3]) else None)
        x=nxt(x,y)
        if n+1 in keep:
            P.append([v.clone() for v in y[:3]])
    torch.cuda.synchronize()
    t2=time.time()
    rows=[[i+1]+[v.cpu().numpy() for v in r] if r else None for i,r in enumerate(RT)]
    return R,P,rows,(t1-t0,t2-t1)


def go(names):
    R,P,rows,(t_load,t_run)=walk([f'{H}/rocks/{n}' for n in names])
    print(f"  Rocks {', '.join(str(int(n[1:])) for n in names)}: {t_run:.1f} s, {t_run/len(names):.1f} s per rock (loading {t_load:.1f} s, GPU memory {torch.cuda.max_memory_allocated()/2**30:.1f} GB)"+(f', {R.steps} steps, {R.forced} at the shortest length without balancing' if M.step_tol else ''),flush=True)
    for m,nm in enumerate(names):
        s=slice(int(R.off[m]),int(R.off[m+1]))
        np.savez_compressed(f'{OUT}/walk_{nm}.npz',steps=[l for l in L[1:]],**{a:np.stack([q[i][s].cpu().numpy() for q in P]).astype('f4') for i,a in enumerate(('p','sw','sg'))})
    pickle.dump(dict(names=names,days=days,rows=rows,seconds=t_run),open(f'{OUT}/rates_{names[0]}.pkl','wb'))

if __name__=='__main__':
    for g in os.environ['GROUPS_'].split('/'):
        go(g.split(','))
