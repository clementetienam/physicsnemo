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
"""The discrete three-phase black-oil equations on the simulator's own connection list (metric units, PyTorch).

Inputs: what the simulator's reader makes of the deck (cells, connections, schedule, fluids, rock curves); model.py."""
import os, sys, copy, numpy as np, torch
from pathlib import Path
# rocks and checkpoints (set by run.py)
WORK=os.environ['EQ_WORK']
SRC=str(Path(__file__).resolve().parents[1])
sys.path.insert(0,SRC)
from model import Model
from rock_curves import Curves
G=9.80665e-5
_first=sorted(Path(WORK,'rocks').glob('*/r_model.json'))
if not _first:
    sys.exit(f'no exported rocks in {WORK}/rocks: run physics_only/run.py rocks')
ROCK0=str(_first[0])[:-len('_model.json')]
M=Model(ROCK0)
RHO=tuple(M.m['density'])
PROCK,CROCK=M.m['rock']
PLO,PHI=M.p_range
# highest pressure an injector may reach when the deck gives none
PMAX=max(600.,PHI)


def interp(x,xp,fp):
    x=x.contiguous()
    j=torch.clamp(torch.searchsorted(xp,x)-1,0,len(xp)-2)
    return fp[j]+((x-xp[j])/(xp[j+1]-xp[j]))*(fp[j+1]-fp[j])


class Fluid:
    VAP=float(M.m['vappars'][0])
    def __init__(s,dev,dt=torch.float64):
        s.dev,s.dt=dev,dt
        # contiguous: compiled code misreads a column cut out of a table
        f=lambda a:torch.as_tensor(np.array(a,float,order='C').copy(),dtype=dt,device=dev)
        o=np.reshape(M.m['pvto'],(-1,6))
        o=o[np.argsort(o[:,1])]
        s.rs,s.pb,s.bo,s.mo=(f(o[:,i]) for i in range(4))
        # slopes of ln Bo and mu above the bubble point; a record without them takes its neighbours'
        ok=o[:,4]>-1e29
        x=np.arange(len(o))
        s.cb,s.cm=(f(np.interp(x,x[ok],o[ok,i]) if ok.any() else 0*x) for i in (4,5))
        s.pg,s.rv,s.bg,s.mg=(f(v) for v in np.reshape(M.m['pvtg'],(-1,4)).T)
        s.pw=[float(v) for v in M.m['pvtw']]
        w=np.reshape(M.m['swof'],(-1,4))
        # Pcow over the moving range of the table, 0 at its first and 1 at its last saturation
        s.pcx,s.pcy=f((w[:,0]-w[0,0])/(w[-1,0]-w[0,0])),f(w[:,3])
    def cells(s,props):
        s.a=Curves(M.m,props,s.dev,s.dt)
        # SWATINIT: each cell's Pcow is scaled so that its starting water is at rest, as the simulator does (src/field_model.cu)
        s.a.pcs=torch.ones_like(s.a.swl)
        if M.m['swatinit_cells']:
            sw,want=(torch.as_tensor(np.array(props[:,i],float,order='C'),dtype=s.dt,device=s.dev) for i in (1,3))
            base=interp(((sw-s.a.swl)/s.a.span).clamp(0,1),s.pcx,s.pcy)
            s.a.pcs=torch.where((want>0)&(base>1e-12),want/base.clamp(min=1e-12),s.a.pcs)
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
        pcw=s.a.pcs*interp(((sw-s.a.swl)/s.a.span).clamp(0,1),s.pcx,s.pcy)
        bo,bg,bw=1/Bo,1/Bg,1/Bw
        return dict(bo=bo,bg=bg,bw=bw,rs=rs,rv=rv,lo=kro/mo,lg=krg/mg,lw=krw/s.pw[3],pc=pcw,rho_o=(RHO[0]+rs*RHO[2])*bo,rho_w=RHO[1]*bw,rho_g=(RHO[2]+rv*RHO[0])*bg)


def accum(R,p,sw,sg,q):
    X=CROCK*(p-PROCK)
    pv=R.pv*(1+X+X*X/2)
    so=1-sw-sg
    return pv*q['bw']*sw, pv*(q['bo']*so+q['rv']*q['bg']*sg), pv*(q['bg']*sg+q['rs']*q['bo']*so)


# the kinds of target in this schedule; set by balance.py
KINDS=(1,2,3,4)
USED=set()


class Wells:
    """what the wells take from and put into each cell, from the deck's schedule: the bottom-hole pressure that meets each well's target, or its pressure limit (no crossflow)"""
    def __init__(s,dev,dt=torch.float64):
        s.dev,s.dt=dev,dt
        s.c={}
    def at(s,k):
        return s.c[k]
    def sinks(s,k,R,F,p,q,preg):
        c,w,wi,Q=s.at(k)
        n=len(Q)
        z=torch.zeros(n,dtype=s.dt,device=s.dev)
        S=lambda v:z.index_add(0,w,v)
        g={a:q[a][c] for a in ('lo','lg','lw','bo','bg','bw','rs','rv','rho_o','rho_w','rho_g')}
        # field averages: pressure, dissolved gas, vaporised oil
        oo,wa,ga,ra,inj,gas,mode,zt,lim,val=Q[:,:10].unbind(1)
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
        I,GA=inj[w]>0,gas[w]>0
        mg=g['bg']*g['lg']+g['rs']*g['bo']*g['lo']
        mw=g['bw']*g['lw']
        # what the target counts: reservoir volume (0 history, 5), oil 1, water 2, gas 3, liquid 4; 6 holds the pressure
        md=mode[w]
        cnt=lt
        b=torch.where(GA,g['bg'],g['bw'])
        for i_,v_ in zip(KINDS,(mo,mw,mg,mo+mw)):
            if i_ in USED:
                cnt=torch.where(md==i_,v_,cnt)
        per=wi*torch.where(I,lt*b,cnt)
        tgt=torch.where(inj>0,-ra,torch.where(mode<1,tr,val))
        lam=wi*lt
        rp=S(wi*(g['lo']*g['rho_o']+g['lw']*g['rho_w']+g['lg']*g['rho_g']))/S(lam).clamp(min=1e-30)
        ri=S(torch.where(GA,g['rho_g'],g['rho_w']))/S(torch.ones_like(wi)).clamp(min=1)
        zc=R.z[c]
        x=p[c]-torch.where(I,ri[w],rp[w])*G*(zc-zt[w])
        sg=torch.where(I,-1.,1.).to(s.dt)
        on=torch.ones_like(x)
        his=(inj<1)&(mode<1)
        t0=tgt
        for _ in range(8):
            bh=(S(per*x*on)-tgt)/S(per*on).clamp(min=1e-30)
            bh=torch.where(inj>0,torch.minimum(bh,lim),torch.maximum(bh,lim))
            if 6 in USED:
                bh=torch.where(mode==6,lim,bh)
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
