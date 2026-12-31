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
"""The correction at prediction: pressure first, then water and gas carried by the flow of that pressure.  Equations only, no data."""
import os,sys,torch,fast_balance as L2,train_equations as Q,balance as eq3
from train_equations import *
import transport as trans,pressure_solver as psol
from transport import evc,totc
MO=sys.modules['fast_loss'].MODE
C=dict(OUTER=int(os.environ.get('OUTER',3)),NWT=int(os.environ.get('NWT',3)),LIN=int(os.environ.get('LIN',30)),TOL=float(os.environ.get('TOL',1e-2)),MX=int(os.environ.get('MX',60)),LIMS=float(os.environ.get('LIMS',.2)),HOLD=int(os.environ.get('HOLD',1)),START=os.environ.get('START','net'),DPX=float(os.environ.get('DPX',60)),STOP=float(os.environ.get('STOP',0)),PR=int(os.environ.get('PR',2)),PR2=int(os.environ.get('PR2',1)))


def _flash(p0,w,g,rs,p,h0,h1,h2):
    q=F.props(p,w,g,torch.minimum(rs,F.rssat(p)),h0,h1,h2)
    kp=((1-w-g)*q['bo']/q['bg']).clamp(min=1e-9)
    f=g+kp*(rs-F.rssat(p))
    return torch.where(f>0,f,f/kp/CX)

_fc=torch.compile(_flash)


def flash(b,p,h):
    return _fc(*b[:4],p,*h)


def _state(X,w,p):
    return torch.minimum(X.clamp(min=0),1-w),(F.rssat(p)+CX*X.clamp(max=0)).clamp(min=0)

state=torch.compile(_state)


def _wells3(k,R,F_,p,q,qw,qg,pr):
    a=W.sinks(k,R,F_,p,q,pr)[0]
    return a,W.sinks(k,R,F_,p,qw,pr)[0][0],W.sinks(k,R,F_,p,qg,pr)[0][2]

wells3=torch.compile(_wells3,dynamic=True)


def _asm(R,A,A0,dt,dv,s0,s1,s2,cw,cg,uw,ug,kc,s,q,fd,w,X,g,rs,e,L0,L2_,swl):
    r=[(A[i]-A0[i])/dt+dv[i]+s0[i] for i in range(3)]
    ww=((s1-s0[0])/e).clamp(min=0)
    wg=((s2-s0[2])/e).clamp(min=0)
    za=torch.zeros_like(cw)
    a,b=R.a,R.b
    add=lambda d,x,y:d+torch.zeros_like(d).index_add(0,a,x).index_add(0,b,y)
    ab=torch.where(uw,cw,za)+kc*s[a]
    ba=torch.where(uw,za,cw)+kc*s[b]
    dgw=add(R.pv*q['bw']/dt+ww,ab,ba)
    un=X<0
    oil=fd.abs()*CX/torch.where(fd>=0,rs[a],rs[b]).clamp(min=1e-6)
    so=(1-w-g).clamp(min=0)
    fa=torch.where(ug&~un[a],cg,za)+torch.where((fd>=0)&un[a],oil,za)
    fb=torch.where(~ug&~un[b],cg,za)+torch.where((fd<0)&un[b],oil,za)
    dgg=add(R.pv*torch.where(un,torch.maximum(CX*q['bo']*so,1e-3*q['bg']),q['bg'])/dt+torch.where(un,torch.zeros_like(wg),wg),fa,fb)
    rg=r[2]-q['rs']*r[1]
    return r[0]/dgw,torch.cat([ba/dgw[a],ab/dgw[b]])[R.cperm],torch.maximum(w-1,-L0),torch.minimum(w-swl,L0),rg/dgg,torch.cat([fb/dgg[a],fa/dgg[b]])[R.cperm],torch.maximum(torch.minimum(X-(1-w),torch.zeros_like(X)),-L2_),L2_

asm=torch.compile(_asm)


def _upd(dw,dx,w,X,L0,l0,L2_,l2,Lm):
    lim=lambda d,L,l:torch.where(d*l<0,torch.minimum(L,.5*l.abs()),(L*1.5).clamp(max=Lm))
    L0=lim(dw,L0,l0)
    dw=torch.minimum(torch.maximum(dw,-L0),L0)
    L2_=lim(dx,L2_,l2)
    dx=torch.minimum(torch.maximum(dx,-L2_),L2_)
    return w-dw,X-dx,L0,dw,L2_,dx

upd=torch.compile(_upd)


def lin2(R,b,v,lo,hi,N):
    S=torch.sparse_csr_tensor(R.crow,R.ccol,v,(len(b),)*2,check_invariants=False)
    x=torch.clamp(b,lo,hi)
    for _ in range(N):
        x=torch.clamp(torch.addmv(b,S,x),lo,hi)
    return x


@torch.no_grad()
def carry2(R,x,p,w,X,n,NW,o=0,uh=None,tr=None):
    G=L2.geo(R)
    if not hasattr(G,'cperm'):
        G.cperm=R.cperm
    dt=days[LF[n+1]]-days[LF[n]]
    h0=x[4]
    A0=L2.start2(R,x)
    c,wl,wi,Q_,wr=R.w[n]
    g,rs=state(X,w,p)
    ut=totc(G,p,w,g,rs,*h0)
    e=trans.EPS
    z=torch.zeros_like(p)
    swl=F.a.swl*.999
    if len(Q_):
        W.c[0]=(c,wl,wi,Q_)
    for it in range(NW):
        A,dv,cw,cg,uw,ug,kc,s,q,qw,qg,pr,fd=evc(G,p,w,g,rs,*h0,ut)
        s0,s1,s2=(wells3 if len(Q_)>1 else _wells3)(0,G,F,p,q,qw,qg,pr[:,wr]) if len(Q_) else ([z]*3,z,z)
        o_=asm(G,A,A0,dt,dv,s0,s1,s2,cw,cg,uw,ug,kc,s,q,fd,w,X,g,rs,e,tr[0],tr[2],swl)
        dw=lin2(R,*o_[:4],C['LIN'])
        dx=lin2(R,*o_[4:],C['LIN'])
        w,X,tr[0],tr[1],tr[2],tr[3]=upd(dw,dx,w,X,*tr,C['LIMS'])
        g,rs=state(X,w,p)
    return w,X


def lin(R,rhs,diag,ab,ba,lo,hi,N):
    v=torch.cat([ba/diag[R.a],ab/diag[R.b]])[R.cperm]
    S=torch.sparse_csr_tensor(R.crow,R.ccol,v,(len(rhs),)*2,check_invariants=False)
    b=rhs/diag
    x=torch.minimum(torch.maximum(b,lo),hi)
    for _ in range(N):
        x=torch.minimum(torch.maximum(torch.addmv(b,S,x),lo),hi)
    return x


def sinkf(R,G,n,h):
    c,wl,wi,Q_,wr=R.w[n]
    if not len(Q_):
        return None
    W.c[0]=(c,wl,wi,Q_)
    return L2.sinks_ if len(Q_)>1 else res._sinks


@torch.no_grad()
def press(R,x,p,w,g,rs,n,again=False):
    MO[:]=['last']
    Q.equation_loss(R,x,(p,w,g,rs),n,'')
    MO[:]=['all']
    r,q,qd,D,_g,A0,dt=R.last
    v=vol(r,qd)
    c,wl,wi,Q_,wr=R.w[n]
    if not hasattr(R,'GR'):
        R.GR={}
    lt=q['lo']+q['lg']+q['lw']
    S_=psol.PSys(R,q,D.clamp(min=1e-9),c,wl,wi*lt[c],len(Q_),R.GR,sm=C.get('SM',2),old=R.S_ if again and C.get('KEEP',1) else None)
    R.S_=S_
    return S_.solve,v


@torch.no_grad()
def carry(R,x,p,w,X,n,NW,o=0,uh=None,tr=None):
    """tr: how far each cell may still move, [water limit, last water move, gas limit, last gas move]; halved when a cell turns round"""
    G=L2.geo(R)
    dt=days[LF[n+1]]-days[LF[n]]
    h0=x[4]
    A0=L2.start2(R,x)
    st=lambda:(torch.minimum(X.clamp(min=0),1-w),(F.rssat(p)+CX*X.clamp(max=0)).clamp(min=0))
    c,wl,wi,Q_,wr=R.w[n]
    sf=sinkf(R,G,n,h0)
    g,rs=st()
    ut=uh if uh is not None else totc(G,p,w,g,rs,*h0) if C['HOLD'] else None
    e=trans.EPS
    z=torch.zeros_like(p)
    L_=C['LIMS']
    if tr is None:
        tr=[torch.full_like(p,L_),z,torch.full_like(p,L_),z]
    def lim(d,L,l):
        t=d*l<0
        return torch.where(t,torch.minimum(L,.5*l.abs()),(L*1.5).clamp(max=L_))
    for it in range(NW):
        A,dv,cw,cg,uw,ug,kc,s,q,qw,qg,pr,fd=evc(G,p,w,g,rs,*h0,ut)
        sk=(lambda u:sf(0,G,F,p,u,pr[:,wr])[0]) if sf else None
        s0=sk(q) if sk else [z]*3
        r=[(A[i]-A0[i])/dt+dv[i]+s0[i] for i in range(3)]
        ww=((sk(qw)[0]-s0[0])/e).clamp(min=0) if sk else z
        wg=((sk(qg)[2]-s0[2])/e).clamp(min=0) if sk else z
        za=torch.zeros_like(cw)
        ab=torch.where(uw,cw,za)
        ba=torch.where(uw,za,cw)
        ka,kb=kc*s[R.a],kc*s[R.b]
        dgw=(R.pv*q['bw']/dt+ww).index_add(0,R.a,ab+ka).index_add(0,R.b,ba+kb)
        sw=lambda L:lin(R,r[0],dgw,ab+ka,ba+kb,torch.maximum(w-1,-L),torch.minimum(w-F.a.swl*.999,L),C['LIN'])
        dw=sw(tr[0])
        tr[0]=lim(dw,tr[0],tr[1])
        dw=torch.minimum(torch.maximum(dw,-tr[0]),tr[0])
        tr[1]=dw
        un=X<0
        oil=fd.abs()*CX/torch.where(fd>=0,rs[R.a],rs[R.b]).clamp(min=1e-6)
        oa=torch.where((fd>=0)&un[R.a],oil,za)
        ob=torch.where((fd<0)&un[R.b],oil,za)
        so=(1-w-g).clamp(min=0)
        fa=torch.where(ug&~un[R.a],cg,za)+oa
        fb=torch.where(~ug&~un[R.b],cg,za)+ob
        dgg=(R.pv*torch.where(un,(CX*q['bo']*so).clamp(min=1e-3*q['bg']),q['bg'])/dt+torch.where(un,z,wg)).index_add(0,R.a,fa).index_add(0,R.b,fb)
        rg=r[2]-q['rs']*r[1]
        dx=lin(R,rg,dgg,fa,fb,torch.maximum(torch.minimum(X-(1-w),z),-tr[2]),tr[2],C['LIN'])
        tr[2]=lim(dx,tr[2],tr[3])
        dx=torch.minimum(torch.maximum(dx,-tr[2]),tr[2])
        tr[3]=dx
        w=w-dw
        X=X-dx
        g,rs=st()
    return w,X


@torch.no_grad()
def loop3(R,x,y,n):
    p,w,g,rs=(v.clone() for v in y[:4]) if C['START']=='net' else (y[0].clone(),x[1].clone(),x[2].clone(),x[3].clone())
    X=torch.where(g>1e-6,g,((rs-F.rssat(p))/CX).clamp(max=0))
    st=lambda:state(X,w,p)
    tr=[torch.full_like(p,C['LIMS']),torch.zeros_like(p),torch.full_like(p,C['LIMS']),torch.zeros_like(p)]
    for o in range(C['OUTER']):
        for k in range(C['PR'] if o==0 else C['PR2']):
            s,v=press(R,x,p,w,*st(),n,k+o>0)
            dp=torch.nan_to_num(s(v,C['TOL'],C['MX'])).clamp(-C['DPX'],C['DPX'])
            p1=(p+dp).clamp(PLO,PHI)
            X=flash((p,w,*st()),p1,x[4])
            p=p1
        w0=w
        w,X=carry2(R,x,p,w,X,n,C['NWT'],o,None,tr)
        if C['STOP'] and float((w-w0).abs().max())<C['STOP'] and float(dp.abs().max())<100*C['STOP']:
            break
    g,rs=st()
    return p,w,g,rs,1-w-g
