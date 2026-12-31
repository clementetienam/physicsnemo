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
"""Pressure system: conjugate gradients with a two-level preconditioner (cells grouped along their strongest connections)."""
import warnings
import torch
f8=torch.float64


def grouping(R,g,li):
    N=len(R.z)
    dev=g.device
    ids=torch.arange(N,device=dev)
    a,b,t=R.a,R.b,g
    for _ in range(li):
        M=int(ids.max())+1
        ia,ib=ids[a],ids[b]
        o=ia!=ib
        ky=torch.minimum(ia[o],ib[o])*M+torch.maximum(ia[o],ib[o])
        u,iv=torch.unique(ky,return_inverse=True)
        w=torch.zeros(len(u),dtype=f8,device=dev).index_add(0,iv,t[o])
        i,j=u//M,u%M
        me=torch.arange(M,device=dev)
        best=torch.zeros(M,dtype=f8,device=dev).scatter_reduce(0,i,w,'amax').scatter_reduce(0,j,w,'amax')
        pt=me.clone()
        m1=w>=best[i]*(1-1e-12)
        pt[i[m1]]=j[m1]
        m2=w>=best[j]*(1-1e-12)
        pt[j[m2]]=i[m2]
        pt=torch.where((pt[pt]==me)&(me<pt),me,pt)
        for _ in range(12):
            pt=pt[pt]
        ids=torch.unique(pt,return_inverse=True)[1][ids]
    m=int(ids.max())+1
    rk=torch.zeros(m,dtype=torch.long,device=dev)
    rk[ids]=R.rid
    cnt=torch.bincount(rk,minlength=R.n)
    od=torch.argsort(rk,stable=True)
    first=torch.cat([cnt.new_zeros(1),cnt.cumsum(0)[:-1]])
    mx=int(cnt.max())
    new=torch.empty_like(od)
    new[od]=torch.arange(m,device=dev)-first[rk[od]]+rk[od]*mx
    ag=new[ids]
    ia,ib=ag[a],ag[b]
    o=ia!=ib
    ix=lambda p,q:p*mx+q%mx
    return dict(ag=ag,mx=mx,o=o.nonzero()[:,0],ij=torch.cat([ix(ia[o],ib[o]),ix(ib[o],ia[o]),ix(ia[o],ia[o]),ix(ib[o],ib[o])]),dd=ix(ag,ag),n=R.n)


class PSys:
    def __init__(s,R,q,D,c,wl,per,nw,GR,LI=3,every=12,sm=2,old=None):
        lt=q['lo']+q['lg']+q['lw']
        g=R.T*torch.maximum(lt[R.a],lt[R.b])
        N=len(D)
        z=lambda k:torch.zeros(k,dtype=f8,device=D.device)
        s.sm=sm
        if old is None and GR.get('t',0)%every==0:
            GR['g']=grouping(R,g,LI)
        if old is None:
            GR['t']=GR.get('t',0)+1
        H=GR['g']
        s.H=H
        mx,n=H['mx'],H['n']
        s.N,s.nw,s.c,s.wl,s.per=N,nw,c,wl,per
        dg=D.index_add(0,R.a,g).index_add_(0,R.b,g)
        s.J=dg.index_add(0,c,per)
        warnings.filterwarnings('ignore',message='.*[Ss]parse.*')
        s.S=torch.sparse_csr_tensor(R.crow,R.ccol,torch.cat([g,g])[R.cperm],(N,N),check_invariants=False)
        s.sp=z(nw).index_add_(0,wl,per).clamp_(min=1e-30) if nw else None
        s.zero=z
        if old is None:
            s.dense(g,D,H,n,mx,nw,c,wl,per)
        else:
            s.Ci=old.Ci
        s.co=[]
        th,de=1.05,.95
        s1=th/de
        rho=1/s1
        for _ in range(sm-1):
            rn=1/(2*s1-rho)
            s.co.append((rn*rho,2*rn/de))
            rho=rn
        s.i0=1/s.J/th
        s.iJ=1/s.J
    def dense(s,g,D,H,n,mx,nw,c,wl,per):
        z=s.zero
        go=g[H['o']]
        C=z(n*mx*mx).index_add_(0,H['ij'],torch.cat([-go,-go,go,go])).index_add_(0,H['dd'],D)
        if nw:
            C.index_add_(0,H['dd'][c],per)
        C=C.reshape(n,mx,mx)
        if nw:
            V=z(n*mx*nw).index_add_(0,H['ag'][c]*nw+wl,per).reshape(n,mx,nw)
            C=C-(V/s.sp)@V.transpose(1,2)
        d=C.diagonal(dim1=1,dim2=2)
        d.copy_(torch.where(d<=0,torch.ones_like(d),d*(1+1e-9)+1e-12))
        L,_i=torch.linalg.cholesky_ex(C)
        s.Ci=torch.cholesky_inverse(L)
    def A0(s,d):
        return s.J*d-s.S@d
    def A(s,d):
        y=s.J*d-s.S@d
        if s.nw:
            y.index_add_(0,s.c,-s.per*(s.zero(s.nw).index_add_(0,s.wl,s.per*d[s.c])/s.sp)[s.wl])
        return y
    def cheb(s,r):
        d=r*s.i0
        z=d
        for a,b in s.co:
            d=a*d+b*s.iJ*(r-s.A0(z))
            z=z+d
        return z
    def M(s,r):
        z=s.cheb(r)
        q=r-s.A(z)
        H=s.H
        z=z+torch.bmm(s.Ci,s.zero(H['n']*H['mx']).index_add_(0,H['ag'],q).reshape(H['n'],H['mx'],1)).reshape(-1)[H['ag']]
        return z+s.cheb(r-s.A(z))
    def solve(s,v,tol,mx):
        b=-v
        x=torch.zeros_like(b)
        r=b
        z=s.M(r)
        d=z
        rz=(r*z).sum()
        n0=(r*r).sum()
        for i in range(mx):
            Ad=s.A(d)
            al=rz/(d*Ad).sum()
            x=x+al*d
            r=r-al*Ad
            if i%6==5 and bool((r*r).sum()<tol*tol*n0):
                break
            z=s.M(r)
            rn=(r*z).sum()
            d=z+rn/rz*d
            rz=rn
        s.its=i+1
        return x
