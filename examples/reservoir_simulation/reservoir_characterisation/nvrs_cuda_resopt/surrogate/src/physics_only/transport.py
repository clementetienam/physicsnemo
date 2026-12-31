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
"""Flow between cells and how it answers to more water or gas in the cell upstream."""
import os,sys,torch,fast_balance as L2,train_equations as Q
from train_equations import *
OUTER=int(os.environ.get('OUTER',2))
NWT=int(os.environ.get('NWT',4))
LIN=int(os.environ.get('LIN',40))
START=os.environ.get('START','net')
CHK=int(os.environ.get('CHK',0))
CHKS=(60,150,220)
GR=9.80665e-5
HOLD=int(os.environ.get('HOLD',1))
EPS=float(os.environ.get('EPS',1e-3))


def flow(R,p,q,ut):
    a,b=R.a,R.b
    dz=(R.z[a]-R.z[b])*GR
    g=[-(q['pc'][a]-q['pc'][b])-0.5*(q['rho_w'][a]+q['rho_w'][b])*dz,-0.5*(q['rho_o'][a]+q['rho_o'][b])*dz,-0.5*(q['rho_g'][a]+q['rho_g'][b])*dz]
    lm=(q['lw'],q['lo'],q['lg'])
    up=lambda d,x:torch.where(d>=0,x[a],x[b])
    dp=p[a]-p[b]
    free=R.th==0
    if ut is not None:
        for _ in range(3):
            l3=[up(dp+gi,l) for gi,l in zip(g,lm)]
            dp=torch.where(free,(ut/R.T.clamp(min=1e-30)-sum(l*gi for l,gi in zip(l3,g)))/sum(l3).clamp(min=1e-6),dp)
    d=[torch.sign(dp+gi)*torch.clamp((dp+gi).abs()-R.th,min=0) for gi in g]
    l3=[up(x,l) for x,l in zip(d,lm)]
    v=[R.T*x*l for x,l in zip(d,l3)]
    bw,bo,bg=q['bw'],q['bo'],q['bg']
    return v[0]*up(d[0],bw),v[1]*up(d[1],bo)+v[2]*up(d[2],bg*q['rv']),v[2]*up(d[2],bg),v[1]*up(d[1],bo*q['rs']),d[0],d[2],sum(v),l3


def ev(R,p,sw,sg,rs,h0,h1,h2,ut):
    """balances at the present fluids, and how the flow of water and of free gas answers to more of either in the cell upstream"""
    H=lambda w,g:(torch.maximum(h0,g),torch.minimum(h1,w+g),h2)
    e=EPS
    q=F.props(p,sw,sg,rs,*H(sw,sg))
    A=accum(R,p,sw,sg,q)
    fw,fo,ff,fd,dw,dg,_u,l3=flow(R,p,q,ut)
    div=lambda f:torch.zeros_like(p).index_add(0,R.a,f).index_add(0,R.b,-f)
    qw=F.props(p,sw+e,sg,rs,*H(sw+e,sg))
    qw['pc']=q['pc']
    f1=flow(R,p,qw,ut)[0]
    qg=F.props(p,sw,sg+e,rs,*H(sw,sg+e))
    f2=flow(R,p,qg,ut)[2]
    cw=torch.where(dw>=0,f1-fw,fw-f1).clamp(min=0)/e
    cg=torch.where(dg>=0,f2-ff,ff-f2).clamp(min=0)/e
    u=((sw-F.a.swl)/(1-F.a.swl)).clamp(0,.9999)
    j=torch.clamp(torch.searchsorted(F.pcx,u.contiguous(),right=True)-1,0,len(F.pcx)-2)
    s=((F.pcy[j+1]-F.pcy[j])/(F.pcx[j+1]-F.pcx[j])).abs()/(1-F.a.swl)
    kc=R.T*l3[0]*(l3[1]+l3[2])/sum(l3).clamp(min=1e-6)*q['bw'][R.a]
    w=(1-sw).clamp(0,1)*R.pv
    z=torch.zeros(R.n,dtype=p.dtype,device=p.device)
    den=z.index_add(0,R.rid,w)
    return A,(div(fw),div(fo),div(ff+fd)),cw,cg,dw>=0,dg>=0,kc,s,q,qw,qg,torch.stack([z.index_add(0,R.rid,w*v)/den for v in (p,q['rs'],q['rv'])]),fd

evc=torch.compile(ev)


def tot(R,p,sw,sg,rs,h0,h1,h2):
    return flow(R,p,F.props(p,sw,sg,rs,torch.maximum(h0,sg),torch.minimum(h1,sw+sg),h2),None)[6]

totc=torch.compile(tot)


def lin(R,rhs,diag,ab,ba):
    """x = (rhs + what comes from the neighbours)/diag, swept LIN times.  ab: from a into b"""
    v=torch.cat([ba/diag[R.a],ab/diag[R.b]])[R.cperm]
    S=torch.sparse_csr_tensor(R.crow,R.ccol,v,(len(rhs),)*2)
    b=rhs/diag
    x=b
    for _ in range(LIN):
        x=torch.addmv(b,S,x)
    return x


@torch.no_grad()
def carry(R,x,p,w,X,n,o=0):
    G=L2.geo(R)
    dt=days[LF[n+1]]-days[LF[n]]
    h0=x[4]
    A0=L2.start2(R,x)
    st=lambda:(torch.minimum(X.clamp(min=0),1-w),(F.rssat(p)+CX*X.clamp(max=0)).clamp(min=0))
    c,wl,wi,Q_,wr=R.w[n]
    W.c[0]=(c,wl,wi,Q_)
    g,rs=st()
    ut=totc(G,p,w,g,rs,*h0) if HOLD else None
    e=EPS
    for it in range(NWT):
        A,dv,cw,cg,uw,ug,kc,s,q,qw,qg,pr=evc(G,p,w,g,rs,*h0,ut)
        sk=(lambda u:(L2.sinks_ if len(Q_)>1 else res._sinks)(0,G,F,p,u,pr[:,wr])[0]) if len(Q_) else None
        z=torch.zeros_like(p)
        s0=sk(q) if sk else [z]*3
        r=[(A[i]-A0[i])/dt+dv[i]+s0[i] for i in range(3)]
        ww=((sk(qw)[0]-s0[0])/e).clamp(min=0) if sk else z
        wg=((sk(qg)[2]-s0[2])/e).clamp(min=0) if sk else z
        za=torch.zeros_like(cw)
        ab=torch.where(uw,cw,za)
        ba=torch.where(uw,za,cw)
        ka,kb=kc*s[R.a],kc*s[R.b]
        dgw=(R.pv*q['bw']/dt+ww).index_add(0,R.a,ab+ka).index_add(0,R.b,ba+kb)
        dw=lin(R,r[0],dgw,ab+ka,ba+kb)
        ab=torch.where(ug,cg,za)
        ba=torch.where(ug,za,cg)
        dgg=(R.pv*q['bg']/dt+wg).index_add(0,R.a,ab).index_add(0,R.b,ba)
        dx=lin(R,r[2]-q['rs']*r[1],dgg,ab,ba)
        if CHK and n in CHKS:
            print(f'  step {n} round {o} update {it} largest move water {float(dw.abs().max()):.4f} gas {float(dx.abs().max()):.4f}  mean {float(dw.abs().mean()):.2e} {float(dx.abs().mean()):.2e}',flush=True)
        w=torch.minimum(torch.maximum(w-dw.clamp(-.2,.2),F.a.swl*.999),torch.ones_like(w))
        X=X-dx.clamp(-.2,.2)
        g,rs=st()
    return w,X
