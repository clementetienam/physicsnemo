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
"""The discrete three-phase black-oil equations of Norne on the simulator's own connection list (metric units, PyTorch).

Inputs: the exported rock (cells, connections, schedule) and the fluid and relative-permeability tables of the deck."""
import os, sys, copy, numpy as np, torch
from pathlib import Path
# rocks and checkpoints (set by run.py)
WORK=os.environ['EQ_WORK']
SRC=str(Path(__file__).resolve().parents[1])
sys.path.insert(0,SRC)
from utils.well_analytic import AnalyticWells
import inspect,textwrap,utils.well_analytic as _wa


def _by_value():
    """gas trapping (carlson by value): the imbibition curve keeps the table's height while KRG differs per cell, so the reversal is matched on krg, not on the table coordinate"""
    t=textwrap.dedent(inspect.getsource(AnalyticWells.relperm))
    a='        imb = inv3(tab, i_["sgcr"]'
    a=a[4:]
    assert t.count(a)==1
    t=t.replace(a,'    tab = self._interp(self._interp(tab, T["sg"], T["krg"]) * self.krg_e / T["krg"][-1], T["krg"], T["sg"])\n'+a)
    ns=dict(vars(_wa))
    exec(t,ns)
    AnalyticWells.relperm=ns['relperm']

_by_value()
from forward.tpfa_residual import _keyword_records
G=9.80665e-5
RHO=(859.5,1033.0,0.854)


def interp(x,xp,fp):
    x=x.contiguous()
    j=torch.clamp(torch.searchsorted(xp,x)-1,0,len(xp)-2)
    return fp[j]+((x-xp[j])/(xp[j+1]-xp[j]))*(fp[j+1]-fp[j])


class Fluid:
    VAP=0.5
    def __init__(s,dev,dt=torch.float64):
        s.dev,s.dt=dev,dt
        f=lambda a:torch.as_tensor(np.asarray(a,float),dtype=dt,device=dev)
        SIM=Path(os.environ['EQ_DECK_DIR'])
        wn=[l.strip() for l in open(sorted(Path(WORK,'rocks').glob('*/r_wells.txt'))[0]) if not l.startswith('DAYS')]
        aw=AnalyticWells([w for w in wn if w.startswith(('B-','D-','E-','K-')) ][:3],dev)
        s.aw=aw
        t=(SIM/'PVT-WET-GAS.INC').read_text(errors='replace')
        o=sorted(_keyword_records(t,'PVTO')[0],key=lambda r:r[1])
        g=_keyword_records(t,'PVTG')[0]
        s.pb=f([r[1] for r in o])
        s.rs=f([r[0] for r in o])
        s.bo=f([r[2] for r in o])
        s.mo=f([r[3] for r in o])
        # undersaturated slopes of ln Bo and mu, per record (last record that has them for the ones without)
        cb,cm=[],[]
        for r in o:
            if len(r)>=7:
                cb.append(np.log(r[-2]/r[2])/(r[-3]-r[1]))
                cm.append((r[-1]-r[3])/(r[-3]-r[1]))
            else:
                cb.append(np.nan)
                cm.append(np.nan)
        cb,cm=np.array(cb),np.array(cm)
        ok=~np.isnan(cb)
        x=np.arange(len(cb))
        s.cb=f(np.interp(x,x[ok],cb[ok]))
        s.cm=f(np.interp(x,x[ok],cm[ok]))
        s.pg,s.rv,s.bg,s.mg=(aw.pvtg[:,i].to(dt) for i in range(4))
        s.pw=aw.pvtw
        from peaceman_check import read_table
        sw=read_table(SIM/'SCAL_NORNE.INC','SWOF')
        s.pcx,s.pcy=f(sw[:,0]),f(sw[:,3])
    def cells(s,K):
        from rate_split_check import SWL_LAYER
        a=copy.copy(s.aw)
        f=lambda v:torch.as_tensor(np.asarray(v,float),dtype=s.dt,device=s.dev)
        a.swl=f(np.asarray(SWL_LAYER)[K])
        a.krw_e=f(s.aw.grid['krw'][K])
        a.krg_e=f(s.aw.grid['krg'][K])
        a.T={k:v.to(s.dt) for k,v in s.aw.T.items()}
        s.a=a
    def rssat(s,p):
        return interp(p,s.pb,s.rs)
    def rvlim(s,p,swh):
        # most vapour a cell without oil can hold
        som=(1-swh).clamp(min=1e-3)
        return interp(p,s.pg,s.rv)*torch.where(som>0.01,(1e-3/som).clamp(1e-3,1)**s.VAP,torch.ones_like(som))
    def props(s,p,sw,sg,rs,sgh=None,swh=None,rvo=None):
        pb=torch.minimum(interp(rs,s.rs,s.pb),p)
        d=p-pb
        Bo=interp(pb,s.pb,s.bo)*torch.exp(interp(pb,s.pb,s.cb)*d)
        mo=interp(pb,s.pb,s.mo)+interp(pb,s.pb,s.cm)*d
        Bg,mg,rv=(interp(p,s.pg,q) for q in (s.bg,s.mg,s.rv))
        X=s.pw[2]*(p-s.pw[0])
        Bw=s.pw[1]/(1+X+X*X/2)
        sgh=sg if sgh is None else torch.maximum(sgh,sg)
        swh=sw+sg if swh is None else torch.minimum(swh,sw+sg)
        krw,kro,krg=s.a.relperm(sw,sg,sgh,swh)
        # VAPPARS: vaporised oil limited by the oil left in the cell
        so,som=(1-sw-sg).clamp(min=0),(1-swh).clamp(min=1e-3)
        rv=rv*torch.where(som>0.01,(so.clamp(min=1e-3)/som).clamp(1e-3,1)**s.VAP,torch.ones_like(so))
        if rvo is not None:
            rv=torch.minimum(rv,rvo)
        pcw=interp(((sw-s.a.swl)/(1-s.a.swl)).clamp(0,1),s.pcx,s.pcy)
        bo,bg,bw=1/Bo,1/Bg,1/Bw
        return dict(bo=bo,bg=bg,bw=bw,rs=rs,rv=rv,lo=kro/mo,lg=krg/mg,lw=krw/s.pw[3],pc=pcw,rho_o=(RHO[0]+rs*RHO[2])*bo,rho_w=RHO[1]*bw,rho_g=(RHO[2]+rv*RHO[0])*bg)


def accum(R,p,sw,sg,q):
    X=4.84e-5*(p-277.0)
    pv=R.pv*(1+X+X*X/2)
    so=1-sw-sg
    return pv*q['bw']*sw, pv*(q['bo']*so+q['rv']*q['bg']*sg), pv*(q['bg']*sg+q['rs']*q['bo']*so)


class Wells:
    """sinks per completion from the deck schedule only: closed-form BHP that meets each well's target (no crossflow)"""
    def __init__(s,pre,dev,dt=torch.float64):
        r=np.fromfile(pre+'_sched.f64').reshape(-1,15)
        s.r=r[(r[:,10]>=0)&(r[:,5]>0)&(r[:,12]>0)&(r[:,11]>0)]
        s.dev,s.dt=dev,dt
        s.c={}
        s.names=[l.strip() for l in open(pre+'_wells.txt') if not l.startswith('DAYS')]
        s.days=np.array([float(x) for x in open(pre+'_wells.txt').readlines()[-1].split()[1:]])
        s.n=len(s.names)
    def at(s,k):
        if k not in s.c:
            r=s.r[s.r[:,0]==k]
            e=r[:,13]
            inj=r[:,2]>0
            r=r[np.where(inj,r[:,9],r[:,6]+r[:,7]+r[:,8])*e>0]
            f=lambda a:torch.as_tensor(a,dtype=s.dt,device=s.dev)
            w=r[:,1].astype(int)
            q=np.zeros((s.n,7))
            q[w]=np.stack([r[:,6]*r[:,13],r[:,7]*r[:,13],r[:,8]*r[:,13],r[:,9]*r[:,13],r[:,2]>0,r[:,3]==1,r[:,4]==1],1).astype(float)
            s.c[k]=(torch.as_tensor(r[:,10].astype(np.int64),device=s.dev),torch.as_tensor(w,device=s.dev),f(r[:,11]),f(q))
        return s.c[k]
    def sinks(s,k,R,F,p,q,preg):
        c,w,wi,Q=s.at(k)
        n=len(Q)
        z=torch.zeros(n,dtype=s.dt,device=s.dev)
        S=lambda v:z.index_add(0,w,v)
        g={a:q[a][c] for a in ('lo','lg','lw','bo','bg','bw','rs','rv','rho_o','rho_w','rho_g')}
        # field averages: pressure, dissolved gas, vaporised oil
        oo,wa,ga,ra,inj,gas,orat=Q[:,:7].unbind(1)
        pr,rsr,rvr=preg
        Bg=interp(pr,F.pg,F.bg)
        X=F.pw[2]*(pr-F.pw[0])
        BW=F.pw[1]/(1+X+X*X/2)
        def resv(o_,w_,g_):
            """reservoir volume of surface rates at field-average conditions (the simulator's rule for history wells)"""
            rse=torch.where(o_>0,torch.minimum(rsr,g_/o_.clamp(min=1e-30)),z)
            rve=torch.where(g_>0,torch.minimum(rvr,o_/g_.clamp(min=1e-30)),z)
            det=(1-rse*rve).clamp(min=1e-12)
            pb=torch.minimum(interp(rse,F.rs,F.pb),pr)
            B=interp(pb,F.pb,F.bo)*torch.exp(interp(pb,F.pb,F.cb)*(pr-pb))
            return ((B-rse*Bg)*o_+(Bg-rve*B)*g_)/det+BW*w_
        tr=resv(oo,wa,ga)
        mo=g['bo']*g['lo']+g['rv']*g['bg']*g['lg']
        lt=g['lo']+g['lg']+g['lw']
        I,GA,OR=inj[w]>0,gas[w]>0,orat[w]>0
        b=torch.where(GA,g['bg'],g['bw'])
        per=wi*torch.where(I,lt*b,torch.where(OR,mo,lt))
        tgt=torch.where(inj>0,-ra,torch.where(orat>0,oo,tr))
        lam=wi*lt
        rp=S(wi*(g['lo']*g['rho_o']+g['lw']*g['rho_w']+g['lg']*g['rho_g']))/S(lam).clamp(min=1e-30)
        ri=S(torch.where(GA,g['rho_g'],g['rho_w']))/S(torch.ones_like(wi)).clamp(min=1)
        zc=R.z[c]
        zt=Q[:,7] if Q.shape[1]>7 else torch.full_like(z,1e9).scatter_reduce(0,w,zc,'amin')
        x=p[c]-torch.where(I,ri[w],rp[w])*G*(zc-zt[w])
        sg=torch.where(I,-1.,1.).to(s.dt)
        on=torch.ones_like(x)
        mg=g['bg']*g['lg']+g['rs']*g['bo']*g['lo']
        mw=g['bw']*g['lw']
        his=(inj<1)&(orat<1)
        t0=tgt
        for _ in range(8):
            bh=(S(per*x*on)-tgt)/S(per*on).clamp(min=1e-30)
            bh=torch.where(inj>0,bh.clamp(max=600.),bh.clamp(min=1.01325))
            on=(sg*(x-bh[w].detach())>0).to(s.dt)
            d=(on*(x-bh[w])*wi).detach()
            tgt=torch.where(his,t0*(S(d*lt)/resv(S(d*mo),S(d*mw),S(d*mg)).clamp(min=1e-9)).clamp(.2,5).detach(),t0)
        dp=on*(x-bh[w])*wi
        no=(~I).to(s.dt)
        ii=I.to(s.dt)
        qo=dp*mo*no
        qw=dp*(g['bw']*g['lw']*no+lt*b*ii*(~GA))
        qg=dp*((g['bg']*g['lg']+g['rs']*g['bo']*g['lo'])*no+lt*b*ii*GA)
        return [torch.zeros_like(p).index_add(0,c,v) for v in (qw,qo,qg)],(bh,S(qw),S(qo),S(qg),on)
