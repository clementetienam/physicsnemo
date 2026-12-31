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
import train_equations as Q
from train_equations import *
import equation_loss as res
from balance import bal
import fast_balance as lean2
lean2.install(bool(int(os.environ.get("COMPILE_NETS","0"))))
import correction as tr2,kernels
kernels.install()
NET.load_state_dict(torch.load(os.environ['CK'],map_location=dev,weights_only=False)['n'])
NET.eval()
OUT=os.environ['OUT']
os.makedirs(OUT,exist_ok=True)
NET[3].forward=lambda I: torch.zeros(I.shape[0],1,*I.shape[2:],device=I.device)


@torch.no_grad()
def go(names,last=247):
    t0=time.time()
    R=Batch([RockData(f'{H}/rocks/{n}') for n in names])
    prep(R)
    F.a=R.Fa
    x=start(R)
    P=[]
    RT=[]
    torch.cuda.synchronize()
    t1=time.time()
    for n in range(last):
        y=None
        for k in range(0 if NONET else int(os.environ.get("NPASS",1))):
            y=Q.step(R,x,n,y,k)[0]
        y=tr2.loop3(R,x,y if y is not None else (*x[:4],1-x[1]-x[2]),n)
        h=(torch.maximum(x[4][0],y[2]),torch.minimum(x[4][1],y[1]+y[2]),x[4][2])
        G_=lean2.geo(R)
        c_,wl_,wi_,Q_,wr_=R.w[n]
        ob=None
        if len(Q_):
            qq,_a,_d,_u,_h,pr_=lean2.core(G_,*y[:4],*h)
            res.W.c[0]=(c_,wl_,wi_,Q_)
            ob=(lean2.sinks_ if len(Q_)>1 else res._sinks)(0,G_,F,y[0],qq,pr_[:,wr_])[1]
        RT.append([v.clone() for v in (R.w[n][4],R.w[n][3][:,4],ob[2],ob[1],ob[3],ob[0])] if len(R.w[n][3]) else None)
        x=nxt(x,y)
        if n+1 in L[1:]:
            P.append([v.clone() for v in y[:3]])
    torch.cuda.synchronize()
    t2=time.time()
    rows=[[i+1]+[v.cpu().numpy() for v in r] if r else None for i,r in enumerate(RT)]
    print(names,f'load {t1-t0:.1f} s, forecast {t2-t1:.1f} s, {(t2-t1)/len(names):.1f} s per rock, peak {torch.cuda.max_memory_allocated()/2**30:.1f} GB',flush=True)
    for m,nm in enumerate(names):
        s=slice(int(R.off[m]),int(R.off[m+1]))
        np.savez_compressed(f'{OUT}/walk_{nm}_247.npz',steps=[l for l in L[1:]],**{a:np.stack([q[i][s].cpu().numpy() for q in P]).astype('f4') for i,a in enumerate(('p','sw','sg'))})
    pickle.dump(dict(names=names,days=days,rows=rows),open(f'{OUT}/rates_{names[0]}.pkl','wb'))

for g in os.environ['GROUPS_'].split('/'):
    go(g.split(','))
