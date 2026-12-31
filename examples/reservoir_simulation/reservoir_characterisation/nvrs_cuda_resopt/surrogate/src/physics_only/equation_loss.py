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
"""The training loss: the leftover of the black-oil equations, read in cells, in blocks of cells and in whole compartments.

Nothing is solved in time and no simulated state is opened."""
import os
os.environ.setdefault('PIECES','1000')
from balance import *
import types
# what counts as one unit of error; 247 steps add up, so the whole-field balance is held tightest
SP_=[float(v) for v in os.environ.get('SP','.05,.05,.05,.05,.02').split(',')]
SW_=float(os.environ.get('SSAT','.002'))
# the same for water and gas, cell to field
SSL=[float(v) for v in os.environ.get('SSL',','.join([str(SW_)]*5)).split(',')]
WNW=float(os.environ.get('WNW',0))
SNW=float(os.environ.get('SNW',.05))
CX=200.
LEV=[(3,4,1),(6,7,3),(12,14,6),(99,199,99)]
WL=[float(v) for v in os.environ.get('WLEV','1,1,1,1,1').split(',')]
ZONE=int(os.environ.get('ZONE',1))
ZLAY=int(os.environ.get('ZLAY',M.weak_layer))
NLV=5+ZONE
assert len(SP_)==len(SSL)==len(WL)==NLV,'one tolerance and weight per level'
JB=[int(v) for v in os.environ.get('JB','').split(',') if v]
JH=int(os.environ.get('JH',1))
WJ=float(os.environ.get('WJ',15))
SJ=float(os.environ.get('SJ',.3))
VB=float(os.environ.get('VB',.1))


def seals(R):
    """layers that hardly connect to the layer above, from the vertical connections of the rock itself: a block of cells never reaches across one, or an error between its two sides could not be seen"""
    K=torch.as_tensor(np.asarray(R.K),device=dev).long()
    a,b=K[R.a],K[R.b]
    lo=torch.minimum(a,b)
    v=(a-b).abs()==1
    Tv=torch.zeros(NZ,dtype=torch.float64,device=dev).index_add(0,lo[v],R.T[v].double()).cpu().numpy()
    N_=np.bincount(np.asarray(R.K),minlength=NZ)
    Tv=Tv/np.maximum(np.minimum(N_,np.roll(N_,-1)),1)
    ok=Tv>0
    cut=np.zeros(NZ,int)
    cut[1:]=(Tv[:-1]<VB*np.median(Tv[ok]))
    R.Tv=Tv
    g=np.cumsum(cut)
    first=np.array([np.flatnonzero(g==q)[0] for q in g])
    return g,first


def levels(R):
    if hasattr(R,'lev'):
        return R.lev
    sg,s1=seals(R)
    kk_=np.asarray(R.K)
    gi=np.concatenate([r.gi for r in R.rs])
    i,j,rk=gi%NX,gi//NX%NY,R.rid.cpu().numpy()
    R.lev=[]
    for a,b,c in LEV:
        u,v=np.unique((((rk*NZ+sg[kk_])*NZ+(kk_-s1[kk_])//c)*NX+i//a)*NY+j//b,return_inverse=True)
        v=torch.as_tensor(v,device=dev)
        R.lev.append((v,len(u),(v[R.a]!=v[R.b])))
    if os.environ.get('COMP','1')=='1':
        R.lev[-1]=compartments(R)
    if ZONE:
        R.lev.insert(-1,zones(R))
    return R.lev


def layered(R,small=200):
    """each compartment cut at the sealing layers"""
    if hasattr(R,'lay'):
        return R.lay
    c=R.lev[-1][0].cpu().numpy() if hasattr(R,'lev') else levels(R)[-1][0].cpu().numpy()
    g=seals(R)[0][np.asarray(R.K)]
    z=c*NZ+g
    n=np.bincount(z)
    last=np.array([z[(c==q)&(n[z]>=small)].max() if ((c==q)&(n[z]>=small)).any() else q*NZ for q in range(c.max()+1)])
    z=np.where(n[z]<small,last[c],z)
    u,v=np.unique(z,return_inverse=True)
    R.lay=(torch.as_tensor(v,device=dev),len(u))
    return R.lay


def zones(R,small=200):
    """each compartment split into its oil and its water part (starting saturation of the deck) and at the layer below which the reservoir hardly connects vertically"""
    c=R.lev[-1][0].cpu().numpy()
    wet=(R.s0[1]>=.9).cpu().numpy()
    low=np.concatenate([r.K for r in R.rs])>=ZLAY
    z=c*4+wet*2+low
    n=np.bincount(z)
    z=np.where(n[z]<small,c*4+wet*2,z)
    n=np.bincount(z)
    z=np.where(n[z]<small,c*4,z)
    u,v=np.unique(z,return_inverse=True)
    v=torch.as_tensor(v,device=dev)
    return v,len(u),(v[R.a]!=v[R.b])


def compartments(R,th=.3,small=200):
    """parts of the reservoir that hardly exchange fluid, found from the rock's own connections; each has to balance by itself. Tiny pieces of a rock are kept together"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    o=[]
    k=0
    for q in R.rs:
        m=q.T>th
        _,l=connected_components(coo_matrix((np.ones(m.sum()),(q.a[m],q.b[m])),shape=(q.N,q.N)),directed=False)
        big=np.flatnonzero(np.bincount(l)>=small)
        t=np.full(l.max()+1,len(big))
        t[big]=np.arange(len(big))
        _,v=np.unique(t[l],return_inverse=True)
        o.append(v+k)
        k+=v.max()+1
    v=torch.as_tensor(np.concatenate(o),device=dev)
    return v,int(k),(v[R.a]!=v[R.b])

WF=float(os.environ.get('WF',0))
SF=float(os.environ.get('SF',.3))
CGT=float(os.environ.get('CGT',1e-3))
CGM=int(os.environ.get('CGM',400))


class Blocks:
    """the coarse matrix, one per rock: rocks do not touch each other, so they are factorised side by side instead of as one large matrix"""
    def __init__(s,R,m,n,d,i,j,g):
        k=('pr',id(m))
        c=R.__dict__.setdefault('prk',{})
        if k not in c:
            q=torch.zeros(n,dtype=torch.long,device=dev)
            q[m]=torch.as_tensor(R.rid,device=dev).long()
            cnt=torch.bincount(q)
            off=torch.cumsum(cnt,0)-cnt
            c[k]=(q,torch.arange(n,device=dev)-off[q],len(cnt),int(cnt.max()))
            assert bool((q[1:]>=q[:-1]).all())
        s.q,s.l,nr,N=c[k]
        q,l=s.q,s.l
        f=lambda a,b:(q[a]*N+l[a])*N+l[b]
        A=torch.zeros(nr*N*N,dtype=d.dtype,device=dev)
        a=torch.arange(n,device=dev)
        pad=torch.ones(nr,N,dtype=torch.bool,device=dev)
        pad[q,l]=False
        dd=d.index_add(0,i,g).index_add(0,j,g)
        A=A.index_add(0,f(a,a),dd).index_add(0,f(i,j),-g).index_add(0,f(j,i),-g).reshape(nr,N,N)
        A.diagonal(dim1=1,dim2=2).add_(pad.to(d.dtype))
        s.sh=(nr,N)
        s.L=torch.linalg.cholesky(A)
    def solve(s,b):
        x=torch.zeros(s.sh,dtype=b.dtype,device=dev).index_put((s.q,s.l),b)
        return torch.cholesky_solve(x[:,:,None],s.L)[s.q,s.l,0]


class Grid:
    """the pressure matrix of one step with everything in it fixed at the forecast: storage on the diagonal, flow between cells off it.  Conjugate gradients, with the diagonal and a coarse grid of blocks as preconditioner"""
    def __init__(s,R,D,g,lev):
        s.a,s.b,s.g,s.D=R.a,R.b,g,D.clamp(min=1e-9)
        s.J=s.D.index_add(0,s.a,g).index_add(0,s.b,g)
        s.m,s.n,cut=lev
        i,j,h=s.m[s.a][cut],s.m[s.b][cut],g[cut]
        n=s.n
        s.C=Blocks(R,s.m,n,torch.zeros(n,dtype=D.dtype,device=dev).index_add(0,s.m,s.D),i,j,h)
    def A(s,x):
        f=s.g*(x[s.a]-x[s.b])
        return (s.D*x).index_add(0,s.a,f).index_add(0,s.b,-f)
    def M(s,r_):
        c=torch.zeros(s.n,dtype=r_.dtype,device=dev).index_add(0,s.m,r_)
        return r_/s.J+s.C.solve(c)[s.m]
    @torch.no_grad()
    def solve(s,b):
        x=torch.zeros_like(b)
        r_=b.clone()
        z=s.M(r_)
        p=z.clone()
        rz=(r_*z).sum()
        r0=rz.clone()
        for it in range(CGM):
            q=s.A(p)
            al=rz/(p*q).sum()
            x+=al*p
            r_-=al*q
            z=s.M(r_)
            n_=(r_*z).sum()
            if it%10==9 and n_<=CGT**2*r0:
                break
            p=z+n_/rz*p
            rz=n_
        s.it=it+1
        return x


class Read(torch.autograd.Function):
    """how many bar every cell is off, all cells read together; the matrix is symmetric, so the way back is the same solve"""
    @staticmethod
    def forward(ctx,v,G):
        ctx.G=G
        return G.solve(v)
    @staticmethod
    def backward(ctx,g):
        return ctx.G.solve(g),None

WZ=float(os.environ.get('WZ',0))
SZ=float(os.environ.get('SZ',.5))
WV=float(os.environ.get('WV',0))
SV=float(os.environ.get('SV',.3))
_sinks=W.sinks
_st={}


def _s(*a,**k):
    o=_sinks(*a,**k)
    _st['s']=o[0]
    return o

W.sinks=_s
VS=int(os.environ.get('VS',0))


def summed(R,r,q,m,n):
    """leftover volume and gas of blocks of cells.  Storage and wells are converted to volume in their own cell; the flow is summed as mass first, so that what moves between two cells of a block cancels exactly, and only the flow across the edge of the block is converted.
    Converting every cell first and summing afterwards lets gas that circulates between cells of different composition create volume"""
    if VS and n<=VS*R.n:
        # whole parts of the reservoir: the volume as the cells themselves read it, and the gas summed as mass.  Converting storage in the cell and flow at the edge reads gas that dissolves on its way as missing volume: 18,000 m3/day for a perfect answer
        S=lambda t:torch.zeros(n,dtype=torch.float64,device=dev).index_add(0,m,t)
        return S(vol(r,q)),S(r[2])-S(q['rs']*R.pv)/S(R.pv)*S(r[1])
    S=lambda t:torch.zeros(n,dtype=torch.float64,device=dev).index_add(0,m,t)
    d=R.dv
    l=[a-b for a,b in zip(r,d)]
    V=S(R.pv)
    av={b:S(q[b]*R.pv)/V for b in ('bw','bo','bg','rs','rv')}
    D=[S(t) for t in d]
    return S(vol(l,q))+vol(D,av),S(l[2]-q['rs']*l[1])+D[2]-av['rs']*D[1]

RB=float(os.environ.get('RB',0))
RBL=int(os.environ.get('RBL',2))


def hs(e,c,l):
    """water and gas: at the cell and the small-block level one place can only pull so hard (logarithm beyond RB units).  At the gas-oil contact a hundredth of a bar moves many cell volumes of gas, which says the pressure is not right yet, not that the gas is wrong; the larger balances keep their full weight"""
    if not RB or l>=RBL:
        return TF.smooth_l1_loss(e/c,torch.zeros_like(e))
    return (RB*torch.log1p(TF.smooth_l1_loss(e/c,torch.zeros_like(e),reduction='none')/RB)).mean()


def equation_loss(R,x0,y,k,part='ps'):
    F.a=R.Fa
    dt=days[LF[k+1]]-days[LF[k]]
    h0=x0[4]
    A0=accum(R,*x0[:3],F.props(*x0[:4],*h0))
    p,sw,sg,rs=y[:4]
    h=(torch.maximum(h0[0],sg),torch.minimum(h0[1],sw+sg),h0[2])
    r,q,o=bal(R,p,sw,sg,rs,h,A0,dt,k)
    with torch.no_grad():
        qd={a:b.detach() for a,b in q.items()}
        p2=p+.5
        q2=F.props(p2,sw,sg,torch.where(sg>1e-6,F.rssat(p2),rs),*h)
        D=(vol([b-a for a,b in zip(accum(R,p,sw,sg,qd),accum(R,p2,sw,sg,q2))],qd)/.5/dt).clamp(min=0)+R.pv*2e-5/dt
        lt=qd['lo']+qd['lg']+qd['lw']
        g=R.T*torch.maximum(lt[R.a],lt[R.b])
        c,w,wi=R.w[k][:3]
        J=D.index_add(0,R.a,g).index_add(0,R.b,g).index_add(0,c,wi*lt[c])
        ow,og=wdiag(R,p,qd,sw,[d.detach() for d in o[6]])
        Vw,Vg=R.pv*qd['bw']/dt,R.pv*qd['bg']/dt
    A1=accum(R,p,sw,sg,q)
    R.dv=[a-(b-c_)/dt-e for a,b,c_,e in zip(r,A1,A0,_st['s'])]
    R.last=(r,q,qd,D,g,A0,dt)
    # and against storage as well as flow: where gas flows easily a large volume error is only a small pressure error, and would hardly be seen
    v=vol(r,qd)
    rg=r[2]-qd['rs']*r[1]
    E=[(v/J,r[0]/(Vw+ow),rg/(Vg+og))]
    EV=[v/(D*J).sqrt()]
    for li,(m,n,cut) in enumerate(levels(R)):
        S=lambda t:torch.zeros(n,dtype=torch.float64,device=dev).index_add(0,m,t)
        Bv,Bg=summed(R,r,qd,m,n)
        gc=g*cut
        cw,cg=wdiag(types.SimpleNamespace(T=R.T*cut,a=R.a,b=R.b),p.detach(),qd,sw.detach(),[d.detach() for d in o[6]])
        EV.append(Bv/(S(D)*S(D).index_add(0,m[R.a],gc).index_add(0,m[R.b],gc)).sqrt())
        E.append((Bv/S(D).index_add(0,m[R.a],gc).index_add(0,m[R.b],gc),S(r[0])/S(Vw+cw),Bg/S(Vg+cg)))
        # leftover of a zone against what the zone itself can store: a few strong contacts with a neighbour must not hide a zone that is off by itself
        if ZONE and li==NLV-3:
            ml,nl=layered(R)
            Sl=torch.zeros(nl,dtype=torch.float64,device=dev).index_add(0,ml,D)
            ZS=summed(R,r,qd,ml,nl)[0]/Sl
            R.ZS=ZS.detach()
        # zones push on each other: the leftover of all zones is read together, so that it is the true number of bar each zone is off
        if ZONE and li==NLV-3:
            i,j=m[R.a][cut],m[R.b][cut]
            gz=(R.T*sum(torch.where(d_.detach()>=0,qd[q_][R.a],qd[q_][R.b]) for d_,q_ in zip(o[6],('lw','lo','lg')))).clamp(min=1e-9)[cut]
            Az=torch.diag(S(D).index_add(0,i,gz).index_add(0,j,gz)).reshape(-1).index_add(0,i*n+j,-gz).index_add(0,j*n+i,-gz).reshape(n,n)
            E[-1]=(torch.linalg.solve(Az,summed(R,r,qd,m,n)[0]),*E[-1][1:])
    EJ=[]
    if 'p' in part:
        # blocks read together: how many bar each block is off when its neighbours are off too; only a way of measuring the same leftover (zero for a state that balances)
        for li in JB:
            m,n,cut=levels(R)[li]
            ck=('fac',li)
            if ck not in R.__dict__.setdefault('fac',{}):
                kk=torch.as_tensor(np.concatenate([q.K for q in R.rs]),device=dev)
                a_,b_,c_=LEV[li]
                R.fac[ck]=torch.where(kk[R.a]!=kk[R.b],1./c_,2./(a_+b_))[cut] if JH else torch.ones(int(cut.sum()),device=dev)
            S=lambda t:torch.zeros(n,dtype=torch.float64,device=dev).index_add(0,m,t)
            i,j=m[R.a][cut],m[R.b][cut]
            gz=(R.T*sum(torch.where(d_.detach()>=0,qd[q_][R.a],qd[q_][R.b]) for d_,q_ in zip(o[6],('lw','lo','lg')))).clamp(min=1e-9)[cut]*R.fac[ck]
            EJ.append(Blocks(R,m,n,S(D),i,j,gz).solve(summed(R,r,qd,m,n)[0]))
    EF=None
    if WF and 'p' in part:
        G_=Grid(R,D,(R.T*sum(torch.where(d_.detach()>=0,qd[q_][R.a],qd[q_][R.b])*(d_.detach()!=0) for d_,q_ in zip(o[6],('lw','lo','lg')))),levels(R)[1])
        EF=Read.apply(v,G_)
        R.EF=EF.detach()
        R.cg=G_.it
    R.EJ=[t.detach() for t in EJ]
    R.EV=[float(t.detach().abs().mean()) for t in EV[:4]]
    gl=(R.T*sum(torch.where(d_.detach()>=0,qd[q_][R.a],qd[q_][R.b]) for d_,q_ in zip(o[6],('lw','lo','lg'))))
    R.fl=(o[5].detach(),gl)
    # what a compartment has not balanced so far has to be made good: added to this step's balance
    if getattr(R,'carry',None) is not None:
        m,n,cut=levels(R)[-1]
        S=lambda t:torch.zeros(n,dtype=torch.float64,device=dev).index_add(0,m,t)
        gc=g*cut
        Bv,Bg=summed(R,r,qd,m,n)
        raw=(Bv,S(r[0]),Bg)
        den=(S(D).index_add(0,m[R.a],gc).index_add(0,m[R.b],gc),S(Vw+cw),S(Vg+cg))
        CAPS=(5.,.01,.01)
        E[-1]=tuple((a+c_/dt)/d for a,c_,d in zip(raw,R.carry,den))
        R.cnew=[torch.minimum(torch.maximum(c_+dt*a.detach(),-k_*d*dt),k_*d*dt) for a,c_,d,k_ in zip(raw,R.carry,den,CAPS)]
    R.E=[tuple(t.detach() for t in e) for e in E]
    h1=lambda t,s:TF.smooth_l1_loss(t/s,torch.zeros_like(t))
    nw=0
    # the same three equations once more, on the well cells and their neighbours only
    if WNW>0 and len(c):
        if k not in R.__dict__.setdefault('near',{}):
            t=torch.zeros(len(p),dtype=torch.bool,device=dev)
            t[c]=True
            u=t.clone()
            u[R.a[t[R.b]]]=True
            u[R.b[t[R.a]]]=True
            R.near[k]=torch.nonzero(u)[:,0]
        z=R.near[k]
        nw=WNW*((h1(E[0][0][z],SNW) if 'p' in part else 0)+(h1(E[0][1][z],SW_)+h1(E[0][2][z],SW_) if 's' in part else 0))
    return nw+(WF*h1(EF,SF) if EF is not None else 0)+(WZ*h1(ZS,SZ) if WZ and ZONE and 'p' in part else 0)+(WV*sum(TF.smooth_l1_loss(t/SV,torch.zeros_like(t)) for t in EV[:4]) if WV and 'p' in part else 0)+WJ*sum(h1(t,SJ) for t in EJ)+sum(w_*((h1(e[0],b) if 'p' in part else 0)+(hs(e[1],c_,l_)+hs(e[2],c_,l_) if 's' in part else 0)) for l_,(w_,e,b,c_) in enumerate(zip(WL,E,SP_,SSL))),[float(e[0].detach().abs().mean()) for e in E]+[float(e[1].detach().abs().mean()) for e in E]+[float(e[2].detach().abs().mean()) for e in E]


def nxt(x,y):
    p,sw,sg,rs=(t.detach() for t in y[:4])
    return p,sw,sg,rs,(torch.maximum(x[4][0],sg),torch.minimum(x[4][1],sw+sg),x[4][2])
