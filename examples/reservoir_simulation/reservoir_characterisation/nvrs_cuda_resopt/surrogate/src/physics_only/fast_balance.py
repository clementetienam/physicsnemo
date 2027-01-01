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
"""The balance of a forecast step, with its arithmetic compiled into a few fused kernels."""
import torch
from fast_loss import *
from balance import fluxes,accum,bal,per_rock
import balance as eq3


def _core(R,p,sw,sg,rs,h0,h1,h2):
    h=(h0,h1,h2)
    q=F.props(p,sw,sg,rs,*h)
    A=accum(R,p,sw,sg,q)
    d,u,dph=fluxes(R,p,q)
    w=(1-sw).clamp(0,1)*R.pv
    den=per_rock(R,w)
    return q,A,d,u,dph,torch.stack([per_rock(R,w*v)/den for v in (p,q['rs'],q['rv'])])


def _deriv(R,p,sw,sg,rs,h0,h1,h2,q,A,dph):
    p2=p+.5
    q2=F.props(p2,sw,sg,torch.where(sg>1e-6,F.rssat(p2),rs),h0,h1,h2)
    D=vol([b-a for a,b in zip(A,accum(R,p2,sw,sg,q2))],q)/.5
    lt=q['lo']+q['lg']+q['lw']
    g=R.T*torch.maximum(lt[R.a],lt[R.b])
    gl=R.T*sum(torch.where(d_>=0,q[u][R.a],q[u][R.b]) for d_,u in zip(dph,('lw','lo','lg')))
    return D,g,gl


def _wd(R,p,sw,q,dph,Vw,Vg,r0,r1,r2):
    ow,og=wdiag(R,p,q,sw,dph)
    return r0/(Vw+ow),(r2-q['rs']*r1)/(Vg+og)

core=torch.compile(_core)
deriv=torch.compile(_deriv)
wd=torch.compile(_wd)
sinks_=torch.compile(res._sinks,dynamic=True)


class Shell:
    pass


def geo(R):
    """only the tensors, so that the compiled code is not tied to the rest of the object"""
    if not hasattr(R,'geo'):
        g=Shell()
        [setattr(g,k,getattr(R,k)) for k in ('T','th','z','pv','a','b','rid','n')]
        R.geo=g
    return R.geo


def start2(R,x0):
    if getattr(R,'k0',None) is not x0[0] or R.k1 is not x0[1] or R.k2 is not x0[2]:
        R.A0c=core(geo(R),*x0[:4],*x0[4])[1]
        R.k0,R.k1,R.k2=x0[0],x0[1],x0[2]
    return R.A0c


@torch.no_grad()
def lean2(R,x0,y,k,need='all'):
    F.a=R.Fa
    G=geo(R)
    dt=days[LF[k+1]]-days[LF[k]]
    h0=x0[4]
    A0=start2(R,x0)
    p,sw,sg,rs=y[:4]
    h=(torch.maximum(h0[0],sg),torch.minimum(h0[1],sw+sg),h0[2])
    q,A,d,u,dph,pr=core(G,p,sw,sg,rs,*h)
    c,wl,wi,Q_,wr=R.w[k]
    W.c[0]=(c,wl,wi,Q_)
    s,o=(sinks_ if len(Q_)>1 else res._sinks)(0,G,F,p,q,pr[:,wr]) if len(Q_) else ([torch.zeros_like(p)]*3,None)
    r=[(A[i]-A0[i])/dt+d[i]+s[i] for i in range(3)]
    D=g=None
    if need!='cell':
        D,g,gl=deriv(G,p,sw,sg,rs,*h,q,A,dph)
        D=(D/dt).clamp(min=0)+R.pv*2e-5/dt
        R.fl=(u,gl)
    R.last=(r,q,q,D,g,A0,dt)
    if need=='last':
        return
    Vw,Vg=R.pv*q['bw']/dt,R.pv*q['bg']/dt
    e1,e2=wd(G,p,sw,q,dph,Vw,Vg,*r)
    if need=='cell':
        R.E=[(None,e1,e2)]
        return
    v=vol(r,q)
    lt=q['lo']+q['lg']+q['lw']
    J=D.index_add(0,R.a,g).index_add_(0,R.b,g).index_add_(0,c,wi*lt[c])
    E=[(v/J,e1,e2)]
    st=torch.stack([D,v,r[0],r[1],r[2],q['rs']*R.pv,Vw,Vg],1)
    for li,(m,n,e,i,j) in enumerate(cuts(R)):
        s_=torch.zeros(n,8,**Z8).index_add_(0,m,st)
        if li not in R.sv:
            R.sv[li]=sadd(n,m,R.pv)
        Bv,Bg=s_[:,1],s_[:,4]-s_[:,5]/R.sv[li]*s_[:,3]
        if not (res.VS and n<=res.VS*R.n):
            R.dv=d
            Bv,Bg=summed(R,r,q,m,n)
        gc=g[e]
        cw,cg=edge(R,p,q,sw,dph,e)
        E.append([Bv/s_[:,0].index_add(0,i,gc).index_add_(0,j,gc),s_[:,2]/(s_[:,6]+sadd(n,m,cw)),Bg/(s_[:,7]+sadd(n,m,cg))])
        if ZONE and li==NLV-3:
            gz=gl[e].clamp(min=1e-9)
            Az=torch.diag(s_[:,0].index_add(0,i,gz).index_add_(0,j,gz)).reshape(-1).index_add_(0,i*n+j,-gz).index_add_(0,j*n+i,-gz).reshape(n,n)
            E[-1][0]=torch.linalg.solve(Az,Bv)
    if getattr(R,'carry',None) is not None:       # training: what a compartment has not balanced so far is added
        den=(s_[:,0].index_add(0,i,gc).index_add_(0,j,gc),s_[:,6]+sadd(n,m,cw),s_[:,7]+sadd(n,m,cg))
        E[-1]=[(a+c_/dt)/e_ for a,c_,e_ in zip((Bv,s_[:,2],Bg),R.carry,den)]
    R.E=[tuple(t) for t in E]


def install(nets=True):
    import fast_loss
    fast_loss.lean=lean2
    fast_loss.install()
    if nets:
        for i in range(4):
            Q.NET[i].forward=torch.compile(Q.NET[i].forward)
