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
"""Rocks as graphs, the wells of every report step, and what the three balances leave over in every cell."""
import os,sys,time,math,json,numpy as np,torch,torch.nn.functional as TF
os.environ.setdefault('NORNE_GRAD_CKPT','1')
import black_oil as phys
from black_oil import *
from utils.model_utils import UFNOModel
dev='cuda'
H=WORK
# report steps the fields are shown at, and between which the networks step
L=M.show
NX,NY,NZ=M.shape
PIECES=int(os.environ.get('PIECES',4))
O=sys.argv[1]
NTR=int(os.environ.get('NTR',100))
EP=int(os.environ.get('EP',100))
BS=int(os.environ.get('BS',4))
LIM=float(os.environ.get('LIM_H',1e9))*3600
LR=float(os.environ.get('LR',5e-4))
os.makedirs(O,exist_ok=True)
torch.manual_seed(1)
rng=np.random.default_rng(1)
f64=lambda a:torch.as_tensor(np.asarray(a),dtype=torch.float64,device=dev)
F=Fluid(dev)
days=M.days
LF=[0]
for _a,_b in zip(L[:-1],L[1:]):
    LF+=[int(v) for v in np.unique(np.round(np.linspace(_a,_b,min(PIECES,_b-_a)+1)))[1:]]
MAXDT=float(os.environ.get('MAXDT',0))
# equation steps of at most MAXDT days made of whole report steps
if MAXDT>0:
    LF=[0]
    for n in range(1,L[-1]+1):
        if n in L or days[n+1]-days[LF[-1]]>MAXDT:
            LF.append(n)
# equation steps; the ones that end on a network step
NF=len(LF)-1


def schedule(d,z):
    """rows of the open wells: the 15 columns of the export, the depth the bottom-hole pressure refers to, its limit, the kind of target and the target itself"""
    W=np.fromfile(d+'/r_sched.f64').reshape(-1,15)
    X=np.fromfile(d+'/r_limits.f64').reshape(-1,4)
    ky=(W[:,0]*1000+W[:,1]).astype(np.int64)
    u,iv=np.unique(ky,return_inverse=True)
    ok=W[:,10]>=0
    # the well's reference depth, or its top connection, open or not
    top=np.full(len(u),1e9)
    np.minimum.at(top,iv[ok],z[W[ok,10].astype(int)])
    datum=np.where(X[:,1]>=0,X[:,1],top[iv])
    inj,his,m=W[:,2]>0,W[:,14]>0,W[:,4]
    if np.isin(m[(W[:,5]>0)],(7,9)).any():
        sys.exit('the label-free equations do not have wells on tubing-head pressure or group control (THP, GRUP)')
    kind=np.where(inj|(his&(m==5)),0,m)
    # a producer's observed pressure is not its limit; an injector without one is held below the highest pressure of the tables
    lim=np.where(inj,np.where(np.isfinite(X[:,0])&(X[:,0]>0),X[:,0],PMAX),np.where(his&(m!=6),1.01325,np.maximum(X[:,0],1.01325)))
    W[:,6:10]=np.where(np.isfinite(W[:,6:10]),W[:,6:10],0)
    f=np.where(np.isfinite(X),X,0)
    val=np.select([kind==1,kind==2,kind==3,kind==4,kind==5],[W[:,6],W[:,7],W[:,8],f[:,2],f[:,3]],0)
    W=np.c_[W,datum,lim,kind,val]
    # a producer on pressure control without a pressure stays shut, as in the simulator
    held=(kind!=6)|(np.isfinite(X[:,0])&(X[:,0]>0))
    return W[ok&held&(W[:,5]>0)&(W[:,12]>0)&(W[:,11]>0)]


def flows(x):
    """does this well do anything in this step: a rate, or a pressure to hold"""
    return (x[17]==6 and x[2]<=0) or ((x[9] if x[2]>0 else max(x[6]+x[7]+x[8],x[18]))*x[13]>0)


class RockData:
    def __init__(s,d):
        c=np.fromfile(d+'/r_cells.f64').reshape(-1,10)
        n=np.fromfile(d+'/r_conns.f64').reshape(-1,5)
        s.gi=c[:,0].astype(int)
        s.K=s.gi//(NX*NY)
        s.z,s.pv=c[:,1],c[:,2]
        s.a,s.b=n[:,0].astype(np.int64),n[:,1].astype(np.int64)
        s.T,s.th=n[:,2],n[:,4]
        N=len(s.gi)
        X=np.fromfile(d+'/r_props.f64').reshape(N,-1)
        s.x0=X[:,:3].T.copy()
        s.rs0=np.minimum(X[:,4],F.rssat(f64(s.x0[0])).cpu().numpy())
        s.props=X
        W=schedule(d,s.z)
        s.wf=[average(W,a,b) for a,b in zip(LF[:-1],LF[1:])]
        s.w=[average(W,a,b) for a,b in zip(L[:-1],L[1:])]
        g=np.zeros((9,NZ,NX,NY),np.float32)
        i=s.gi%NX
        j=s.gi//NX%NY
        s.idx=s.K*NX*NY+i*NY+j
        G9=g.reshape(9,-1)
        ts=lambda kd:np.log10(1e-6+np.bincount(s.a[kd],s.T[kd],N)+np.bincount(s.b[kd],s.T[kd],N))
        for q,v in enumerate([np.ones(N),(np.log(c[:,3]+1e-3)-4)/3,c[:,2]/(c[:,6]*c[:,7]*c[:,8])*3,(np.log10(c[:,2])-4)/1.,*(ts(n[:,3].astype(int)==k)/3 for k in (0,1,2,3)),(c[:,1]-M.z_scale[0])/M.z_scale[1]]):
            G9[q,s.idx]=v
        s.stat=torch.as_tensor(g,device=dev)
        s.N=N


def average(W,n0,n1):
    """schedule averaged over the interval; a well that changes role counts as two"""
    D=days[n1]-days[n0]
    acc={}
    for x in W[(W[:,0]>=n0)&(W[:,0]<n1)]:
        k=int(x[0])
        f=(days[k+1]-days[k])/D
        if not flows(x):
            continue
        USED.add(int(x[17]))
        w=acc.setdefault((int(x[1]),int(x[2]),int(x[3]) if x[2]>0 else 0,int(x[4]) if x[2]<=0 else 0),[{},{},x[15:18]])
        w[0][k]=(f,x[6]*x[13],x[7]*x[13],x[8]*x[13],x[9]*x[13],x[18]*x[13])
        c=int(x[10])
        w[1][c]=w[1].get(c,0)+f*x[11]
    Q=[]
    c=[]
    w=[]
    wi=[]
    for i,(key,(rt,cc,zt)) in enumerate(acc.items()):
        s=np.array(list(rt.values()))
        q=(s[:,:1]*s[:,1:]).sum(0)
        Q.append([*q[:4],key[1]>0,key[1]>0 and key[2]==1,zt[2],zt[0],zt[1],q[4],key[0]])
        for a,b in cc.items():
            c.append(a)
            w.append(i)
            wi.append(b)
    return np.array(c,int),np.array(w,int),np.array(wi,float),np.array(Q,float).reshape(-1,11)


class Batch:
    """several rocks as one graph"""
    def __init__(s,rs,fine=True):
        s.rs=rs
        off=np.cumsum([0]+[r.N for r in rs])
        cat=lambda k:np.concatenate([getattr(r,k) for r in rs])
        s.off=off
        s.K=cat('K')
        s.z,s.pv,s.T,s.th=(f64(cat(k)) for k in ('z','pv','T','th'))
        ti=lambda a:torch.as_tensor(a,device=dev)
        s.a,s.b=(ti(np.concatenate([getattr(r,k)+o for r,o in zip(rs,off)])) for k in 'ab')
        s.rid=ti(np.repeat(np.arange(len(rs)),[r.N for r in rs]))
        s.idx=ti(np.concatenate([r.idx+i*NX*NY*NZ for i,r in enumerate(rs)]))
        s.stat=torch.stack([r.stat for r in rs])
        s.n=len(rs)
        F.cells(cat('props'))
        s.Fa=F.a
        i,j=cat('gi')%NX,cat('gi')//NX%NY
        rk=np.repeat(np.arange(len(rs)),[r.N for r in rs])
        ky=((s.K//3)*(NX//6+1)+i//6)*(NY//7+1)+j//7
        ag=np.zeros(len(ky),np.int64)
        u=[np.unique(ky[rk==m],return_inverse=True) for m in range(len(rs))]
        s.nmax=max(len(v[0]) for v in u)
        for m,v in enumerate(u):
            ag[rk==m]=v[1]+m*s.nmax
        s.ag=ti(ag)
        row=torch.cat([s.a,s.b])
        col=torch.cat([s.b,s.a])
        NN=len(ky)
        s.cperm=torch.argsort(row*NN+col)
        s.ccol=col[s.cperm]
        s.crow=torch.cat([torch.zeros(1,dtype=torch.long,device=dev),torch.bincount(row,minlength=NN).cumsum(0)])
        s.w=[]
        s.wch=[]
        for k,fn in [(k,True) for k in range(NF) if fine]+[(k,False) for k in range(len(L)-1)]:
            c,w,wi,Q,wr=[],[],[],[],[]
            nw=0
            for i,r in enumerate(rs):
                rw=r.wf[k] if fn else r.w[k]
                # no open well yet
                if len(rw[0])==0:
                    continue
                a,b,d,e=rw
                c.append(a+off[i])
                w.append(b+nw)
                wi.append(d)
                Q.append(e)
                wr+= [i]*len(e)
                nw+=len(e)
            c,w,wi,Q=(np.concatenate(v) if v else d for v,d in ((c,np.zeros(0,np.int64)),(w,np.zeros(0,np.int64)),(wi,np.zeros(0)),(Q,np.zeros((0,11)))))
            t=(ti(c),ti(w),f64(wi),f64(Q),ti(np.array(wr,np.int64)))
            if fn:
                s.w.append(t)
                continue
            sh=t[2]/torch.zeros(nw,dtype=torch.float64,device=dev).index_add(0,t[1],t[2])[t[1]]
            q=t[3][t[1]]
            ch=torch.zeros(3,s.n*NX*NY*NZ,device=dev)
            inj=q[:,4]>0
            gas=q[:,5]>0
            for j,v in enumerate([sh*q[:,3]*(inj&~gas)/500,sh*q[:,3]*(inj&gas)/2e5,sh*(q[:,0]+q[:,1]+q[:,2]*0.004)*(~inj)/500]):
                ch[j].index_add_(0,s.idx[t[0]],torch.log1p(v.clamp(min=0)*10).float())
            s.wch.append(ch.reshape(3,s.n,NZ,NX,NY).transpose(0,1))
        s.x0=[f64(np.concatenate([r.x0[k] for r in rs])) for k in range(3)]+[f64(cat('rs0'))]
    def grid(s,v):
        return torch.zeros(s.n*NX*NY*NZ,device=dev).index_put((s.idx,),v.float()).reshape(s.n,1,NZ,NX,NY)
    def cells(s,g):
        return g.reshape(-1)[s.idx]

W=Wells(dev)


def vol(r,q):
    d=1-q['rs']*q['rv']
    return r[0]/q['bw']+(r[1]*(1/q['bo']-q['rs']/q['bg'])+r[2]*(1/q['bg']-q['rv']/q['bo']))/d


def fluxes(R,p,q,ut=None):
    """net outflow of the three components; with ut the total (reservoir-volume) flow of every connection is held and only its split changes. Returns also ut and the pressure drop used"""
    a,b=R.a,R.b
    dz=(R.z[a]-R.z[b])*G
    g=[-(q['pc'][a]-q['pc'][b])-0.5*(q['rho_w'][a]+q['rho_w'][b])*dz,-0.5*(q['rho_o'][a]+q['rho_o'][b])*dz,-0.5*(q['rho_g'][a]+q['rho_g'][b])*dz]
    lm=(q['lw'],q['lo'],q['lg'])
    dp=p[a]-p[b]
    ph=lambda d:torch.sign(d)*torch.clamp(d.abs()-R.th,min=0)
    up=lambda d,x:torch.where(d>=0,x[a],x[b])
    free=R.th==0
    if ut is not None:
        for _ in range(3):
            L3=[up(dp+gi,l) for gi,l in zip(g,lm)]
            dp=torch.where(free,(ut/R.T.clamp(min=1e-30)-sum(l*gi for l,gi in zip(L3,g)))/sum(L3).clamp(min=1e-6),dp)
    d=[ph(dp+gi) for gi in g]
    v=[R.T*x*up(x,l) for x,l in zip(d,lm)]
    ub=lambda x,f:up(x,f)
    bw,bo,bg=q['bw'],q['bo'],q['bg']
    f=(v[0]*ub(d[0],bw),v[1]*ub(d[1],bo)+v[2]*ub(d[2],bg*q['rv']),v[2]*ub(d[2],bg)+v[1]*ub(d[1],bo*q['rs']))
    return [torch.zeros_like(p).index_add_(0,a,x).index_add_(0,b,-x) for x in f],sum(v),d


def per_rock(R,v):
    """sum over the cells of each rock.  One rock is summed directly: compiled, index_add into a single element reads the tables wrongly and gives NaN (PyTorch 2.x)"""
    if R.n==1:
        return v.sum()[None]
    return torch.zeros(R.n,dtype=v.dtype,device=v.device).index_add(0,R.rid,v)


def bal(R,p,sw,sg,rs,h,A0,dt,k,ut=None):
    q=F.props(p,sw,sg,rs,*h)
    w=(1-sw).clamp(0,1)*R.pv
    av=lambda v:per_rock(R,w*v)/per_rock(R,w)
    pr=torch.stack([av(p),av(q['rs']),av(q['rv'])])
    c,wl,wi,Q,wr=R.w[k]
    W.c[0]=(c,wl,wi,Q)
    s,o=W.sinks(0,R,F,p,q,pr[:,wr])
    A=accum(R,p,sw,sg,q)
    d,u,dph=fluxes(R,p,q,ut)
    return [(A[i]-A0[i])/dt+d[i]+s[i] for i in range(3)],q,(*o,u,dph)


def flash(p,sw,sg,rs,q):
    """splits a cell's gas between free and dissolved at pressure p (sg may be negative: gas still missing from saturated oil)"""
    so=(1-sw-sg.clamp(min=0)).clamp(min=0)
    m=rs-F.rssat(p)
    f=q['bo']*so/q['bg']
    e=sg+m*f
    g=torch.minimum(e.clamp(min=0),1-sw)
    so2=(1-sw-g).clamp(min=0)
    rn=F.rssat(p)+torch.where(so2>1e-6,e.clamp(max=0)*q['bg']/(q['bo']*so2.clamp(min=1e-6)),torch.zeros_like(p))
    return g,rn.clamp(min=0)


def wdiag(R,p,q,sw,dph):
    o=[]
    for dphi,lam in ((dph[0],q['bw']/F.pw[3]*0.7),(dph[2],q['bg']/0.022)):
        f=R.T*dphi.abs()*3.
        o.append(lam*torch.zeros_like(p).index_add(0,R.a,torch.where(dphi>0,f,0*f)).index_add(0,R.b,torch.where(dphi<0,f,0*f)))
    u=((sw-F.a.swl)/F.a.span).clamp(0,.9999)
    j=torch.clamp(torch.searchsorted(F.pcx,u.contiguous(),right=True)-1,0,len(F.pcx)-2)
    dp=((F.pcy[j+1]-F.pcy[j])/(F.pcx[j+1]-F.pcx[j])).abs()*F.a.pcs/F.a.span
    m=q['lw']*q['bw']
    f=R.T*torch.maximum(m[R.a],m[R.b])
    o[0]=o[0]+2*torch.zeros_like(sw).index_add(0,R.a,f).index_add(0,R.b,f)*dp
    return o


def state(x0,p,sw,sg,rs=None,rvo=None):
    p=p.detach().double().clamp(PLO,PHI)
    sw=torch.maximum(sw.detach().double().clamp(0,1),F.a.swl*0.999)
    sg=torch.minimum(sg.detach().double().clamp(min=0),1-sw)
    return p,sw,sg,torch.minimum(x0[3] if rs is None else rs,F.rssat(p)),(torch.maximum(x0[4][0],sg),torch.minimum(x0[4][1],sw+sg),torch.full_like(p,1e9) if rvo is None else rvo)

kw=dict(width=32,modes=[8,16,24],layers=4,padding=8,n_unet=2,decoder=128)


def start(R):
    p,sw,sg,rs=R.x0
    return p,sw,sg,rs,(sg,sw+sg,torch.full_like(p,1e9))
