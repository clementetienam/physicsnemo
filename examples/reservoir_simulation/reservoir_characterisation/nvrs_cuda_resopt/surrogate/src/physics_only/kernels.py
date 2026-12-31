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
"""The two long loops of the correction, flow sweeps and pressure solve, as compiled launches (kernels.cu)."""
import ctypes,torch,os
L=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libkernels.so'))
P=ctypes.c_void_p
I=ctypes.c_int
Db=ctypes.c_double
L.sweeps.argtypes=[I]+[P]*8+[I]
L.pcg.argtypes=[I]*5+[P]*12+[Db]*2+[P]*3+[Db,I]
i4=torch.int32


def idx(R):
    if not hasattr(R,'i4'):
        R.i4=(R.crow.to(i4).contiguous(),R.ccol.to(i4).contiguous())
    return R.i4


def full(R,t,n):
    return t.expand(n).contiguous() if t.numel()==1 or t.dim()==0 else t.contiguous()


def sweeps(R,b,v,lo,hi,N):
    n=len(b)
    rp,ci=idx(R)
    b,v,lo,hi=(t.contiguous() for t in (b,v,full(R,lo,n),full(R,hi,n)))
    x=torch.empty_like(b)
    y=torch.empty_like(b)
    e=L.sweeps(n,*(t.data_ptr() for t in (rp,ci,v,b,lo,hi,x,y)),N)
    assert e==0,e
    return y if N%2 else x


def solve(s,v,tol,mx):
    n=s.N
    H=s.H
    x=torch.empty_like(v)
    r=(-v).contiguous()
    rp,ci=idx(s.R)
    ag=H.setdefault('ag4',H['ag'].to(i4).contiguous())
    W=torch.empty(5*n+2*H['n']*H['mx']+s.nw+64,dtype=v.dtype,device=v.device)
    c,wl=s.c.to(i4).contiguous(),s.wl.to(i4).contiguous()
    assert len(s.co)==1
    p=lambda t:t.data_ptr() if t is not None else None
    Sv=s.sv.contiguous()
    per=s.per.contiguous()
    q=[s.J.contiguous(),s.iJ.contiguous(),s.i0.contiguous()]
    Ci=s.Ci.contiguous()
    k=L.pcg(n,len(c),s.nw,H['n'],H['mx'],p(rp),p(ci),p(Sv),*map(p,q),p(c),p(wl),p(per),p(s.sp),p(ag),p(Ci),*s.co[0],p(x),p(r),p(W),tol,mx)
    assert k>=0,k
    s.its=k
    return x


class _Z:
    pass


def _w3(R,F_,W_,p,q,qw,qg,pr,c,wl,wi,Q_):
    """the wells at the present fluids, at slightly more water and at slightly more gas, as three copies side by side"""
    nc,nw=len(c),len(Q_)
    K=('lo','lg','lw','bo','bg','bw','rs','rv','rho_o','rho_w','rho_g')
    g={k:torch.cat([q[k][c],qw[k][c],qg[k][c]]) for k in K}
    G=_Z()
    G.z=R.z[c].repeat(3)
    W_.c[0]=(torch.arange(3*nc,device=c.device),torch.cat([wl,wl+nw,wl+2*nw]),wi.repeat(3),Q_.repeat(3,1))
    o=W_.sinks(0,G,F_,p[c].repeat(3),g,pr.repeat(1,3))[0]
    ad=lambda v:torch.zeros_like(p).index_add(0,c,v)
    return [ad(v[:nc]) for v in o],ad(o[0][nc:2*nc]),ad(o[2][2*nc:])


def wells(k,R,F_,p,q,qw,qg,pr):
    import equation_loss as res
    W=res.W
    w=W.c[0]
    r=_wc(R,F_,W,p,q,qw,qg,pr,*w)
    W.c[0]=w
    return r

_wc=torch.compile(_w3,dynamic=True)
KEEP=int(os.environ.get('KEEPC',4))
NW=[int(v) for v in os.environ.get('NWS','2,2,3').split(',') if v]


def install():
    """puts the compiled launches in place of the Python loops"""
    import correction as tr2,pressure_solver as psol,gc
    o=psol.PSys.__init__
    def init(s,R,q,D,c,wl,per,nw,GR,**k):
        o(s,R,q,D,c,wl,per,nw,GR,**k)
        s.R=R
        s.sv=s.S.values()
    psol.PSys.__init__=init
    psol.PSys.solve=solve
    tr2.lin2=sweeps
    tr2.wells3=wells
    tr2._wells3=wells
    d0=psol.PSys.dense
    def dense(s,g,D,H,n,mx,nw,c,wl,per):
        """the coarse factor is only a preconditioner: keep it for a few steps while groups and wells are the same"""
        k=(nw,len(c))
        o=H.get('C')
        if KEEP>1 and o is not None and o[0]==k and o[2]<KEEP:
            s.Ci=o[1]
            H['C']=(k,o[1],o[2]+1)
            return
        d0(s,g,D,H,n,mx,nw,c,wl,per)
        H['C']=(k,s.Ci,1)
    psol.PSys.dense=dense
    c0=tr2.carry2
    def carry(R,x,p,w,X,n,nn,o=0,*a):
        return c0(R,x,p,w,X,n,NW[min(o,len(NW)-1)],o,*a)
    tr2.carry2=carry
    gc.collect()
    gc.freeze()
    gc.disable()
