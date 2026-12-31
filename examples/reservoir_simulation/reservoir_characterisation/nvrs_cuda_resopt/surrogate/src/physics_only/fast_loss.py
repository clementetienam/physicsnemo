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
"""The same equations for a forecast: only what a forecast reads, without the terms of the loss."""
import os,types,numpy as np,torch
import equation_loss as res, train_equations as Q
from equation_loss import *
from balance import bal,vol,wdiag
from equation_loss import levels,layered,Blocks
Z8=dict(dtype=torch.float64,device=dev)


def sadd(n,m,t):
    return torch.zeros(n,**Z8).index_add_(0,m,t)


def cuts(R):
    """edges between groups, as fixed lists instead of masks"""
    if not hasattr(R,'cx'):
        R.cx=[]
        for m,n,cut in levels(R):
            e=torch.nonzero(cut)[:,0]
            R.cx.append((m,n,e,m[R.a[e]],m[R.b[e]]))
        R.sv={}
    return R.cx


def start0(R,x0):
    """content of the cells at the start of the step: once per step"""
    if getattr(R,'k0',None) is not x0[0] or R.k1 is not x0[1] or R.k2 is not x0[2]:
        R.A0c=accum(R,*x0[:3],F.props(*x0[:4],*x0[4]))
        R.k0,R.k1,R.k2=x0[0],x0[1],x0[2]
    return R.A0c


@torch.no_grad()
def lean(R,x0,y,k,need='all'):
    F.a=R.Fa
    dt=days[LF[k+1]]-days[LF[k]]
    h0=x0[4]
    A0=start0(R,x0)
    p,sw,sg,rs=y[:4]
    h=(torch.maximum(h0[0],sg),torch.minimum(h0[1],sw+sg),h0[2])
    r,q,o=bal(R,p,sw,sg,rs,h,A0,dt,k)
    dph=o[6]
    D=g=None
    if need!='cell':
        p2=p+.5
        q2=F.props(p2,sw,sg,torch.where(sg>1e-6,F.rssat(p2),rs),*h)
        D=(vol([b-a for a,b in zip(accum(R,p,sw,sg,q),accum(R,p2,sw,sg,q2))],q)/.5/dt).clamp(min=0)+R.pv*2e-5/dt
        lt=q['lo']+q['lg']+q['lw']
        g=R.T*torch.maximum(lt[R.a],lt[R.b])
        gl=R.T*sum(torch.where(d_>=0,q[u][R.a],q[u][R.b]) for d_,u in zip(dph,('lw','lo','lg')))
        R.fl=(o[5],gl)
    R.last=(r,q,q,D,g,A0,dt)
    if need=='last':
        return
    fw,fg=(R.T*d_.abs()*3. for d_ in (dph[0],dph[2]))
    lw_,lg_=q['bw']/F.pw[3]*.7,q['bg']/.022
    Vw,Vg=R.pv*q['bw']/dt,R.pv*q['bg']/dt
    rg=r[2]-q['rs']*r[1]
    if need=='cell':
        ow,og=wdiag(R,p,q,sw,dph)
        R.E=[(None,r[0]/(Vw+ow),rg/(Vg+og))]
        return
    c,w,wi=R.w[k][:3]
    v=vol(r,q)
    J=D.index_add(0,R.a,g).index_add_(0,R.b,g).index_add_(0,c,wi*lt[c])
    ow,og=wdiag(R,p,q,sw,dph)
    E=[(v/J,r[0]/(Vw+ow),rg/(Vg+og))]
    st=torch.stack([D,v,r[0],r[1],r[2],q['rs']*R.pv,Vw,Vg],1)
    for li,(m,n,e,i,j) in enumerate(cuts(R)):
        s=torch.zeros(n,8,**Z8).index_add_(0,m,st)
        if li not in R.sv:
            R.sv[li]=sadd(n,m,R.pv)
        Bg=s[:,4]-s[:,5]/R.sv[li]*s[:,3]
        gc=g[e]
        cw,cg=edge(R,p,q,sw,dph,e)
        Ep=s[:,1]/s[:,0].index_add(0,i,gc).index_add_(0,j,gc)
        E.append([Ep,s[:,2]/(s[:,6]+sadd(n,m,cw)),Bg/(s[:,7]+sadd(n,m,cg))])
        if ZONE and li==NLV-3:
            gz=gl[e].clamp(min=1e-9)
            Az=torch.diag(s[:,0].index_add(0,i,gz).index_add_(0,j,gz)).reshape(-1).index_add_(0,i*n+j,-gz).index_add_(0,j*n+i,-gz).reshape(n,n)
            E[-1][0]=torch.linalg.solve(Az,s[:,1])
    R.E=[tuple(t) for t in E]


def edge(R,p,q,sw,dph,e):
    T=torch.zeros_like(R.T)
    T[e]=R.T[e]
    return wdiag(types.SimpleNamespace(T=T,a=R.a,b=R.b),p,q,sw,dph)

NEED={'leftover_now':'all','conserve':'last'}
MODE=['all']


def eql(R,x0,y,k,part='ps'):
    lean(R,x0,y,k,MODE[0])
    return None,None


def install():
    Q.equation_loss=eql
    for n_,m_ in NEED.items():
        f=getattr(Q,n_)
        def g(*a,_f=f,_m=m_,_n=n_,**k_):
            o=MODE[:]
            MODE[:]=[_m]
            try:
                return _f(*a,**k_)
            finally:
                MODE[:]=o
        setattr(Q,n_,g)
