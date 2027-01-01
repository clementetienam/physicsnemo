// SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
// SPDX-FileCopyrightText: All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Author: Clement Etienam
// One report step of the correction (correction.py: loop3) as one compiled program: pressure, then water and gas carried
// by the flow of that pressure, for many rocks side by side.  The formulas are those of black_oil.py, rock_curves.py,
// balance.py and transport.py.  Balances are in double precision, the two linear solves inside in single.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdint>
typedef double D; typedef float S;
#define DEV static __device__ __forceinline__
static const double GRAV=9.80665e-5;

struct Col{S v;int o;const S*p;};                 // an end point: one number, or one per cell
struct Tab{int n;const D*x;};               // abscissae of a table
enum{SWL,SWCR,SWU,SGL,SGCR,SGU,SOWCR,SOGCR,KRW,KRO,KRG,NEP};
enum{T_SWLO,T_SWUP,T_SWCR,T_SOWCR,T_SGLO,T_SGUP,T_SGCR,T_SOGCR,NT};
// filled by step.py, field by field in this order
struct Model{
  int n,m,nr,three,hyst,match_g,match_o,pad;            // cells, connections, rocks
  const D *z,*pv,*T,*th; const int *a,*b,*rid,*crow,*ccol,*ce; // ce: connection*2 + (1 when the cell is its second end)
  int no,ng,nw,ns,ngs,pad2;                             // lengths of PVTO, PVTG, Pcow, SWOF, SGOF
  const S *rs,*pb,*bo,*mo,*cb,*cm,*pg,*rv,*bg,*mg,*pcx,*pcy,*sw,*krw,*krow,*sg,*krg,*krog;
  D pw[4],rho[3],prock,crock,plo,phi,vap; S t[NT];
  Col d[NEP],i[NEP]; const D *swl,*span,*pcs; const S *swf;
};
struct Wells{int np,nw;const int *c,*wl,*wp,*wr;const D *wi,*Q;};  // perforations by well; Q: 11 columns per well
struct Opt{int outer,pr,pr2,nwt[3],lin,mx;D tol,lims,dpx,eps,cx,move,still;};
struct Work{
  S *q;            // 12 fluid properties of every cell
  S *v;            // 10: lo lg lw rv rho_g with a little more water, then with a little more gas
  D *A,*A0,*si,*av; S *fl,*ut,*slope; D *on;
  D *p,*w,*X,*g,*r,*L0,*l0,*L2,*l2;
  S *gv; S *ax;    // rows of the two sweeps, 2 per entry
  S *rb,*lo,*hi,*x1,*x2;   // 2 per cell
  S *G,*Dg,*J,*iJ,*i0,*per,*isp; S *cgx,*cgr,*cgz,*cgd,*cgA,*cgq,*cgt,*rc,*xc,*ww; D *dot; int *nm;
};
enum{BO,BG,BW,RS,RV,LO,LG,LW,PC,RHOO,RHOW,RHOG,NQ};

DEV int below(const S*x,int n,S v){int l=0,h=n;while(l<h){int k=(l+h)>>1;if(x[k]<v)l=k+1;else h=k;}int j=l-1;return j<0?0:(j>n-2?n-2:j);}
DEV int upto(const S*x,int n,S v){int l=0,h=n;while(l<h){int k=(l+h)>>1;if(x[k]<=v)l=k+1;else h=k;}int j=l-1;return j<0?0:(j>n-2?n-2:j);}
DEV S at(const S*x,const S*f,int j,S v){return f[j]+((v-x[j])/(x[j+1]-x[j]))*(f[j+1]-f[j]);}
DEV S ip(const S*x,const S*f,int n,S v){return at(x,f,below(x,n,v),v);}
DEV S ipc(const S*x,const S*f,int n,S v){return ip(x,f,n,fminf(fmaxf(v,x[0]),x[n-1]));}
DEV S ipr(const S*x,const S*f,int n,S v){ // the same on a table read backwards (x falling in memory)
  v=fminf(fmaxf(v,x[n-1]),x[0]);int l=0,h=n;while(l<h){int k=(l+h)>>1;if(x[n-1-k]<v)l=k+1;else h=k;}int j=l-1;j=j<0?0:(j>n-2?n-2:j);int u=n-1-j;
  return f[u]+(v-x[u])/(x[u-1]-x[u])*(f[u-1]-f[u]);}
DEV S ep(const Col&c,int i){return c.p?c.p[i]:c.v;}
DEV S line(S s,S x1,S x2,S t1,S t2){S d=x2-x1;return d>1e-12f?t1+(s-x1)*(t2-t1)/d:t1;}
DEV S map3(int three,S s,S x1,S x2,S x3,S t1,S t2,S t3){
  if(three&&x2>x1+1e-12f&&x3>x2+1e-12f&&t2>=t1&&t3>=t2)return s<=x2?t1+(s-x1)*(t2-t1)/fmaxf(x2-x1,1e-12f):t2+(s-x2)*(t3-t2)/fmaxf(x3-x2,1e-12f);
  return line(s,x1,x3,t1,t3);}
DEV S inv(S y,S a,S b,S u,S v){return v-u>1e-12f?a+(y-u)*(b-a)/fmaxf(v-u,1e-12f):a;}
DEV S back(int three,S y,S x1,S x2,S x3,S t1,S t2,S t3){
  if(three&&x2>x1+1e-12f&&x3>x2+1e-12f&&t2>=t1&&t3>=t2)return (y<t2||(t2>t1&&y<=t2))?inv(y,x1,x2,t1,t2):inv(y,x2,x3,t2,t3);
  return inv(y,x1,x3,t1,t3);}
DEV S gasmap(const Model&M,const Col*e,int i,S s,bool bk){const S*t=M.t;
  S x1=ep(e[SGCR],i),x2=1-ep(e[SOGCR],i)-ep(e[SWL],i),x3=ep(e[SGU],i),a=t[T_SGCR],b=1-t[T_SOGCR]-t[T_SWLO],c=t[T_SGUP];
  return bk?back(M.three,s,x1,x2,x3,a,b,c):map3(M.three,s,x1,x2,x3,a,b,c);}
DEV S oilmap(const Model&M,const Col*e,int i,S s,bool bk){const S*t=M.t;
  S l=ep(e[SGL],i),x1=ep(e[SWL],i)+l,x2=ep(e[SWCR],i)+l,x3=1-ep(e[SOWCR],i),a=t[T_SWLO]+t[T_SGLO],b=t[T_SWCR]+t[T_SGLO],c=1-t[T_SOWCR];
  return bk?back(M.three,s,x1,x2,x3,a,b,c):map3(M.three,s,x1,x2,x3,a,b,c);}
struct Hy{bool g,o;S dg,dow;};              // which curves a cell is on, and the shift of the returning ones
DEV Hy hyst(const Model&M,int i,S Sg,S ow,S sgh,S swh){
  Hy h={false,false,0,0};if(!M.hyst)return h;
  h.g=Sg<sgh;h.o=ow>swh;
  if(h.g&&sgh>ep(M.d[SGCR],i)){S t=gasmap(M,M.d,i,sgh,false);
    if(M.match_g)t=ipc(M.krg,M.sg,M.ngs,ipc(M.sg,M.krg,M.ngs,t)*ep(M.d[KRG],i)/ep(M.i[KRG],i));
    h.dg=gasmap(M,M.i,i,t,true)-sgh;}
  if(h.o&&swh<2){S t=oilmap(M,M.d,i,swh,false);
    if(M.match_o)t=ipr(M.krow,M.sw,M.ns,ipc(M.sw,M.krow,M.ns,t)*ep(M.d[KRO],i)/ep(M.i[KRO],i));
    h.dow=oilmap(M,M.i,i,t,true)-swh;}
  return h;}
DEV void relperm(const Model&M,int i,S Sw,S Sg,S sgh,S swh,S&krw,S&kro,S&krg){
  const S*t=M.t;const Col*d=M.d;S swl=M.swf[i],sw=fmaxf(Sw,swl),ow=sw+Sg;Hy h=hyst(M,i,Sg,ow,sgh,swh);
  const Col*ge=h.g?M.i:d,*oe=h.o?M.i:d;
  S sgl=ep(d[SGL],i);
  krw=ipc(M.sw,M.krw,M.ns,map3(M.three,Sw,ep(d[SWCR],i),1-ep(d[SOWCR],i)-sgl,ep(d[SWU],i),t[T_SWCR],1-t[T_SOWCR]-t[T_SGLO],t[T_SWUP]))*ep(d[KRW],i);
  krg=ipc(M.sg,M.krg,M.ngs,gasmap(M,ge,i,Sg+h.dg,false))*ep(ge[KRG],i);
  S krow=ipc(M.sw,M.krow,M.ns,oilmap(M,oe,i,ow+h.dow,false))*ep(oe[KRO],i);
  S krog=ipc(M.sg,M.krog,M.ngs,map3(M.three,Sg+sw-swl,sgl,ep(d[SGCR],i),1-swl-ep(d[SOGCR],i),t[T_SGLO],t[T_SGCR],1-t[T_SWLO]-t[T_SOGCR]))*ep(ge[KRO],i);
  S w=sw-swl,s=w+Sg,both=.5f*(krow+krog);
  if(s<=.5e-5f){kro=both;return;}
  S mix=(Sg*krog+w*krow)/fmaxf(s,1e-30f);
  if(s<1e-5f){S a=(1e-5f-s)/.5e-5f;kro=a*both+(1-a)*mix;}else kro=mix;}
struct Pvt{S bo,bg,bw,mo,mg,rv;};
DEV Pvt pvt(const Model&M,S p,S rs){
  Pvt o;S pb=fminf(ip(M.rs,M.pb,M.no,rs),p),d=p-pb;int j=below(M.pb,M.no,pb);
  o.bo=expf(-at(M.pb,M.cb,j,pb)*d)/at(M.pb,M.bo,j,pb);o.mo=at(M.pb,M.mo,j,pb)+at(M.pb,M.cm,j,pb)*d;
  j=below(M.pg,M.ng,p);o.bg=1/at(M.pg,M.bg,j,p);o.mg=at(M.pg,M.mg,j,p);o.rv=at(M.pg,M.rv,j,p);
  S X=(S)M.pw[2]*(p-(S)M.pw[0]);o.bw=(1+X+X*X/2)/(S)M.pw[1];return o;}
DEV S vapf(const Model&M,S so,S som){S q=(S)som;return q>.01f?powf(fminf(fmaxf(fmaxf((S)so,1e-3f)/q,1e-3f),1.f),(S)M.vap):1.f;}
DEV S rssat(const Model&M,S p){return ip(M.pb,M.rs,M.no,p);}
DEV void content(const Model&M,int i,D p,D sw,D sg,D rs,D rv,const Pvt&f,D*A){
  D X=M.crock*(p-M.prock),pv=M.pv[i]*(1+X+X*X/2),so=1-sw-sg;
  A[0]=pv*f.bw*sw;A[1]=pv*(f.bo*so+rv*f.bg*sg);A[2]=pv*(f.bg*sg+rs*f.bo*so);}

#define IDX(n) int i=blockIdx.x*256+threadIdx.x;if(i>=(n))return;
#define Q_(k) W.q[(k)*(size_t)M.n+i]
// state from the single gas unknown X: free gas when positive, gas missing from the oil when negative
__global__ void k_state(Model M,Work W,D cx){IDX(M.n)D X=W.X[i],w=W.w[i];W.g[i]=fmin(fmax(X,0.),1-w);W.r[i]=fmax(rssat(M,W.p[i])+cx*fmin(X,0.),0.);}
__global__ void k_begin(Model M,Work W,const D*y0,const D*y1,const D*y2,const D*y3,D cx,D lim){IDX(M.n)
  D p=y0[i],g=y2[i];W.p[i]=p;W.w[i]=y1[i];W.X[i]=g>1e-6?g:fmin((y3[i]-rssat(M,p))/cx,0.);W.L0[i]=W.L2[i]=lim;W.l0[i]=W.l2[i]=0;}
// fluid in place at the start of the step
__global__ void k_start(Model M,Work W,const D*p,const D*w,const D*g,const D*rs,const D*h1,const D*h2){IDX(M.n)
  Pvt f=pvt(M,p[i],rs[i]);D swh=fmin(h1[i],w[i]+g[i]);D rv=fmin((D)f.rv*vapf(M,fmax(1-w[i]-g[i],0.),fmax(1-swh,1e-3)),h2[i]);
  D A[3];content(M,i,p[i],w[i],g[i],rs[i],rv,f,A);for(int k=0;k<3;k++)W.A0[k*(size_t)M.n+i]=A[k];}
// fluid properties; more=1: fluid in place and how it answers to pressure; more=2: fluid in place, and mobilities at a little more water and gas
__global__ void k_props(Model M,Work W,const D*h0,const D*h1,const D*h2,int more,D e,D dt){IDX(M.n)
  const size_t n=M.n;D p=W.p[i],w=W.w[i],g=W.g[i],rs=W.r[i];Pvt f=pvt(M,p,rs);D sgh=fmax(h0[i],g),swh=fmin(h1[i],w+g);S krw,kro,krg;
  relperm(M,i,w,g,sgh,swh,krw,kro,krg);
  D rv=fmin((D)f.rv*vapf(M,fmax(1-w-g,0.),fmax(1-swh,1e-3)),h2[i]);
  S u=(S)((w-M.swl[i])/M.span[i]),uc=fminf(fmaxf(u,0.f),1.f);
  const S ro=1/f.mo,rg=1/f.mg,rw=(S)(1/M.pw[3]);Q_(BO)=(S)f.bo;Q_(BG)=(S)f.bg;Q_(BW)=(S)f.bw;Q_(RS)=(S)rs;Q_(RV)=(S)rv;Q_(LO)=kro*ro;Q_(LG)=krg*rg;Q_(LW)=krw*rw;
  Q_(PC)=M.pcs[i]*ip(M.pcx,M.pcy,M.nw,uc);Q_(RHOO)=(M.rho[0]+rs*M.rho[2])*f.bo;Q_(RHOW)=M.rho[1]*f.bw;Q_(RHOG)=(M.rho[2]+rv*M.rho[0])*f.bg;
  if(!more)return;
  D A[3];content(M,i,p,w,g,rs,rv,f,A);for(int k=0;k<3;k++)W.A[k*n+i]=A[k];
  if(more==1){
    D p2=p+.5,r2=g>1e-6?rssat(M,p2):rs;Pvt f2=pvt(M,p2,r2);D rv2=fmin((D)f2.rv*vapf(M,fmax(1-w-g,0.),fmax(1-swh,1e-3)),h2[i]),B[3];
    content(M,i,p2,w,g,r2,rv2,f2,B);S R=(S)rs,U=(S)rv,d=1-R*U,a=(S)(B[0]-A[0]),b=(S)(B[1]-A[1]),c=(S)(B[2]-A[2]);
    S V=a/f.bw+(b*(1/f.bo-R/f.bg)+c*(1/f.bg-U/f.bo))/d;
    W.Dg[i]=(S)fmax(fmax(V/.5/dt,0.)+M.pv[i]*2e-5/dt,1e-9);return;}
  uc=fminf(fmaxf(u,0.f),.9999f);int j=upto(M.pcx,M.nw,uc);W.slope[i]=fabs((M.pcy[j+1]-M.pcy[j])/(M.pcx[j+1]-M.pcx[j]))*M.pcs[i]/M.span[i];
  for(int k=0;k<2;k++){D w2=k?w:w+e,g2=k?g+e:g,sh=fmax(h0[i],g2),wh=fmin(h1[i],w2+g2);relperm(M,i,w2,g2,sh,wh,krw,kro,krg);
    D v2=fmin((D)f.rv*vapf(M,fmax(1-w2-g2,0.),fmax(1-wh,1e-3)),h2[i]);S*o=W.v+k*5*n+i;
    o[0]=kro*ro;o[n]=krg*rg;o[2*n]=krw*rw;o[3*n]=v2;o[4*n]=(M.rho[2]+v2*M.rho[0])*f.bg;}}
// averages over every rock, weighted by the room water leaves: pressure, dissolved gas, vaporised oil
__global__ void k_avg(Model M,Work W){int i0=blockIdx.x*256,t=threadIdx.x,i=i0+t;__shared__ D s[4][256];int r0=M.rid[i0];D v[4]={0,0,0,0};
  if(i<M.n){D w=fmin(fmax(1-W.w[i],0.),1.)*M.pv[i];D u[4]={w*W.p[i],w*Q_(RS),w*Q_(RV),w};if(M.rid[i]==r0)for(int k=0;k<4;k++)v[k]=u[k];else for(int k=0;k<4;k++)atomicAdd(W.av+k*M.nr+M.rid[i],u[k]);}
  for(int k=0;k<4;k++)s[k][t]=v[k];__syncthreads();
  for(int h=128;h;h>>=1){if(t<h)for(int k=0;k<4;k++)s[k][t]+=s[k][t+h];__syncthreads();}
  if(!t)for(int k=0;k<4;k++)atomicAdd(W.av+k*M.nr+r0,s[k][0]);}

struct Flow{S fw,fo,ff,fd,dw,dg,ut,l[3];};
DEV Flow flow(const Model&M,const Work&W,int e,const S*l,const S*rg,const S*rv,bool hold,bool full){
  const size_t n=M.n;int a=M.a[e],b=M.b[e];const S*q=W.q;S dz=(S)((M.z[a]-M.z[b])*GRAV),T=(S)M.T[e],th=(S)M.th[e],dp=(S)(W.p[a]-W.p[b]);
  S la[3]={l[2*n+a],l[a],l[n+a]},lb[3]={l[2*n+b],l[b],l[n+b]};     // water, oil, gas
  S gr[3]={-(q[PC*n+a]-q[PC*n+b])-.5f*(q[RHOW*n+a]+q[RHOW*n+b])*dz,-.5f*(q[RHOO*n+a]+q[RHOO*n+b])*dz,-.5f*(rg[a]+rg[b])*dz};
  if(hold&&th==0){S u=W.ut[e]/fmaxf(T,1e-30f);for(int k=0;k<3;k++){S s=0,c=0;for(int j=0;j<3;j++){S x=dp+gr[j]>=0?la[j]:lb[j];s+=x;c+=x*gr[j];}dp=(u-c)/fmaxf(s,1e-6f);}}
  Flow f;S d[3],v[3];for(int j=0;j<3;j++){S x=dp+gr[j];d[j]=copysignf(fmaxf(fabsf(x)-th,0.f),x);if(x==0)d[j]=0;f.l[j]=d[j]>=0?la[j]:lb[j];v[j]=T*d[j]*f.l[j];}
  f.ut=v[0]+v[1]+v[2];f.dw=d[0];f.dg=d[2];int u0=d[0]>=0?a:b,u1=d[1]>=0?a:b,u2=d[2]>=0?a:b;
  f.fw=v[0]*q[BW*n+u0];f.ff=v[2]*q[BG*n+u2];if(full){f.fo=v[1]*q[BO*n+u1]+f.ff*rv[u2];f.fd=v[1]*q[BO*n+u1]*q[RS*n+u1];}
  return f;}
#define BASE W.q+LO*(size_t)M.n,W.q+RHOG*(size_t)M.n,W.q+RV*(size_t)M.n
__global__ void k_total(Model M,Work W){IDX(M.m)W.ut[i]=flow(M,W,i,BASE,false,false).ut;}
// flows and the conductance of the pressure system
__global__ void k_pflow(Model M,Work W){IDX(M.m)const size_t m=M.m,n=M.n;Flow f=flow(M,W,i,BASE,false,true);W.fl[i]=f.fw;W.fl[m+i]=f.fo;W.fl[2*m+i]=f.ff+f.fd;
  int a=M.a[i],b=M.b[i];const S*q=W.q;W.G[i]=(S)(M.T[i]*fmaxf(q[LO*n+a]+q[LG*n+a]+q[LW*n+a],q[LO*n+b]+q[LG*n+b]+q[LW*n+b]));}
// flows, and how they answer to more water or gas in the cell upstream
__global__ void k_sflow(Model M,Work W,D e_,D cx_){IDX(M.m)const size_t m=M.m,n=M.n;int a=M.a[i],b=M.b[i];const S e=(S)e_,cx=(S)cx_;
  Flow f=flow(M,W,i,BASE,true,true),f1=flow(M,W,i,W.v,W.v+4*n,W.v+3*n,true,false),f2=flow(M,W,i,W.v+5*n,W.v+9*n,W.v+8*n,true,false);
  bool uw=f.dw>=0,ug=f.dg>=0,na=W.X[a]<0,nb=W.X[b]<0;S cw=fmaxf(uw?f1.fw-f.fw:f.fw-f1.fw,0.f)/e,cg=fmaxf(ug?f2.ff-f.ff:f.ff-f2.ff,0.f)/e;
  S kc=M.T[i]*f.l[0]*(f.l[1]+f.l[2])/fmaxf(f.l[0]+f.l[1]+f.l[2],1e-6f)*W.q[BW*n+a];
  S oil=fabsf(f.fd)*cx/fmaxf(f.fd>=0?W.q[RS*n+a]:W.q[RS*n+b],1e-6f);S*o=W.fl+i;
  o[0]=f.fw;o[m]=f.fo;o[2*m]=f.ff+f.fd;o[3*m]=(uw?cw:0)+kc*W.slope[a];o[4*m]=(uw?0:cw)+kc*W.slope[b];
  o[5*m]=(ug&&!na?cg:0)+(f.fd>=0&&na?oil:0);o[6*m]=(!ug&&!nb?cg:0)+(f.fd<0&&nb?oil:0);}

// wells: the bottom-hole pressure that meets each target, or the limit (black_oil.py: Wells.sinks); one thread per well
DEV D resv(const Model&M,D o,D w,D g,D pr,D rsr,D rvr,D Bg,D BW){
  D rs=o>0?fmin(rsr,g/fmax(o,1e-30)):0,rv=g>0?fmin(rvr,o/fmax(g,1e-30)):0,det=fmax(1-rs*rv,1e-12),pb=fmin((D)ip(M.rs,M.pb,M.no,rs),pr);
  int j=below(M.pb,M.no,pb);D B=at(M.pb,M.bo,j,pb)*exp(at(M.pb,M.cb,j,pb)*(pr-pb));return ((B-rs*Bg)*o+(Bg-rv*B)*g)/det+BW*w;}
__global__ void k_wells(Model M,Work W,Wells L,int nv,D*rate){int t=blockIdx.x*64+threadIdx.x;if(t>=L.nw*nv)return;const size_t n=M.n;int w=t%L.nw,v=t/L.nw,nr=M.nr,r=L.wr[w];
  const D*Q=L.Q+11*w;const S*q=W.q;D oo=Q[0],wa=Q[1],ga=Q[2],ra=Q[3],zt=Q[7],lim=Q[8],val=Q[9];bool inj=Q[4]>0,gas=Q[5]>0;int mode=(int)Q[6];
  D tv=W.av[3*nr+r],pr=W.av[r]/tv,rsr=W.av[nr+r]/tv,rvr=W.av[2*nr+r]/tv,Bg=ip(M.pg,M.bg,M.ng,pr),X=M.pw[2]*(pr-M.pw[0]),Bwr=M.pw[1]/(1+X+X*X/2);
  const S*lm=v?W.v+(v-1)*5*n:q+LO*n,*rvv=v?lm+3*n:q+RV*n,*rgg=v?lm+4*n:q+RHOG*n;D*on=W.on+(size_t)v*L.np;int k0=L.wp[w],k1=L.wp[w+1];
  D sl=0,sr=0,sg=0;for(int k=k0;k<k1;k++){int c=L.c[k];D lo=lm[c],lg=lm[n+c],lw=lm[2*n+c];sl+=L.wi[k]*(lo+lg+lw);sr+=L.wi[k]*(lo*q[RHOO*n+c]+lw*q[RHOW*n+c]+lg*rgg[c]);sg+=gas?rgg[c]:q[RHOW*n+c];}
  D rho=inj?sg/fmax((D)(k1-k0),1.):sr/fmax(sl,1e-30),t0=inj?-ra:(mode<1?resv(M,oo,wa,ga,pr,rsr,rvr,Bg,Bwr):val),tg=t0,bh=0;bool his=!inj&&mode<1;
#define PERF int c=L.c[k];D lo=lm[c],lg=lm[n+c],lw=lm[2*n+c],lt=lo+lg+lw,bo=q[BO*n+c],bg=q[BG*n+c],bw=q[BW*n+c],mo=bo*lo+rvv[c]*bg*lg,mg=bg*lg+q[RS*n+c]*bo*lo,mw=bw*lw,x=W.p[c]-rho*GRAV*(M.z[c]-zt);
  for(int k=k0;k<k1;k++)on[k]=1;
  for(int s=0;s<8;s++){D a=0,b=0,was=tg;bool same=true;
    for(int k=k0;k<k1;k++){PERF D cnt=inj?lt*(gas?bg:bw):mode==1?mo:mode==2?mw:mode==3?mg:mode==4?mo+mw:lt;D pe=L.wi[k]*cnt*on[k];a+=pe*x;b+=pe;}
    bh=(a-tg)/fmax(b,1e-30);bh=inj?fmin(bh,lim):fmax(bh,lim);if(mode==6)bh=lim;
    D dl=0,d1=0,d2=0,d3=0;
    for(int k=k0;k<k1;k++){PERF bool o=(inj?-(x-bh):x-bh)>0;if(o!=(on[k]>0))same=false;on[k]=o;if(o&&his){D d=(x-bh)*L.wi[k];dl+=d*lt;d1+=d*mo;d2+=d*mw;d3+=d*mg;}}
    if(his)tg=t0*fmin(fmax(dl/fmax(resv(M,d1,d2,d3,pr,rsr,rvr,Bg,Bwr),1e-9),.2),5.);if(same&&fabs(tg-was)<=1e-9*fabs(was))break;}
  D so=0,sw=0,sgg=0;
  for(int k=k0;k<k1;k++){PERF D d=on[k]*(x-bh)*L.wi[k],qo=inj?0:d*mo,qw=inj?(gas?0:d*lt*bw):d*mw,qg=inj?(gas?d*lt*bg:0):d*mg;
    if(!v){atomicAdd(W.si+c,qw);atomicAdd(W.si+n+c,qo);atomicAdd(W.si+2*n+c,qg);so+=qo;sw+=qw;sgg+=qg;}else atomicAdd(W.si+(2+v)*n+c,v==1?qw:qg);}
  if(rate&&!v){rate[w]=bh;rate[L.nw+w]=sw;rate[2*L.nw+w]=so;rate[3*L.nw+w]=sgg;}}

// left-over volume of every cell: right-hand side and diagonal of the pressure system
__global__ void k_prhs(Model M,Work W,D dt){IDX(M.n)const size_t n=M.n,m=M.m;D d[3]={0,0,0};S j=W.Dg[i];
  for(int k=M.crow[i];k<M.crow[i+1];k++){int e=M.ce[k]>>1;bool s=M.ce[k]&1;for(int c=0;c<3;c++){D f=W.fl[c*m+e];d[c]+=s?-f:f;}j+=W.G[e];}
  S r[3];for(int c=0;c<3;c++)r[c]=(S)((W.A[c*n+i]-W.A0[c*n+i])/dt+d[c]+W.si[c*n+i]);
  S bo=Q_(BO),bg=Q_(BG),rs=Q_(RS),rv=Q_(RV);W.cgr[i]=-(S)(r[0]/Q_(BW)+(r[1]*(1/bo-rs/bg)+r[2]*(1/bg-rv/bo))/(1-rs*rv));W.J[i]=j;}
__global__ void k_pdiag(int np,Model M,Work W,Wells L){int i=blockIdx.x*256+threadIdx.x;if(i>=np)return;const size_t n=M.n;int c=L.c[i];S v=(S)(L.wi[i]*(W.q[LO*n+c]+W.q[LG*n+c]+W.q[LW*n+c]));W.per[i]=v;atomicAdd(W.J+c,v);atomicAdd(W.isp+L.wl[i],v);}
__global__ void k_pinv(Model M,Work W,S th){IDX(M.n)W.iJ[i]=1/W.J[i];W.i0[i]=1/(W.J[i]*th);}
__global__ void k_isp(int n,S*x){IDX(n)x[i]=1/fmaxf(x[i],1e-30f);}
// rows of the water and gas sweeps
__global__ void k_rows(Model M,Work W,D dt_,D e_,D cx_){IDX(M.n)const size_t n=M.n,m=M.m;D d[3]={0,0,0};S ow=0,og=0,dt=(S)dt_,e=(S)e_,cx=(S)cx_;
  for(int k=M.crow[i];k<M.crow[i+1];k++){int c=M.ce[k]>>1,s=M.ce[k]&1;for(int j=0;j<3;j++){D f=W.fl[j*m+c];d[j]+=s?-f:f;}ow+=W.fl[(3+s)*m+c];og+=W.fl[(5+s)*m+c];}
  S r[3];D id=1/dt_;for(int c=0;c<3;c++)r[c]=(S)((W.A[c*n+i]-W.A0[c*n+i])*id+d[c]+W.si[c*n+i]);
  D w=W.w[i],X=W.X[i];S bo=Q_(BO),bg=Q_(BG),pv=(S)M.pv[i]/dt,L0=(S)W.L0[i],L2=(S)W.L2[i];bool un=X<0;S aw=fmaxf((S)(W.si[3*n+i]-W.si[i])/e,0.f),ag=un?0:fmaxf((S)(W.si[4*n+i]-W.si[2*n+i])/e,0.f);
  S dw=1/(pv*Q_(BW)+aw+ow),dg=1/(pv*(un?fmaxf(cx*bo*fmaxf((S)(1-w-W.g[i]),0.f),1e-3f*bg):bg)+ag+og);
  W.rb[2*i]=r[0]*dw;W.rb[2*i+1]=(r[2]-Q_(RS)*r[1])*dg;W.lo[2*i]=fmaxf((S)(w-1),-L0);W.hi[2*i]=fminf((S)(w-M.swl[i]*.999),L0);W.lo[2*i+1]=fmaxf(fminf((S)(X-(1-w)),0.f),-L2);W.hi[2*i+1]=L2;
  for(int k=M.crow[i];k<M.crow[i+1];k++){int c=M.ce[k]>>1,s=M.ce[k]&1;W.ax[2*k]=W.fl[(4-s)*m+c]*dw;W.ax[2*k+1]=W.fl[(6-s)*m+c]*dg;}}
__global__ void k_sweep(int n,const int*rp,const int*ci,const float2*v,const float2*b,const float2*lo,const float2*hi,const float2*x,float2*y){IDX(n)
  float2 s=b[i];if(x)for(int k=rp[i];k<rp[i+1];k++){float2 u=x[ci[k]],a=v[k];s.x+=a.x*u.x;s.y+=a.y*u.y;}float2 l=lo[i],h=hi[i];s.x=fminf(fmaxf(s.x,l.x),h.x);s.y=fminf(fmaxf(s.y,l.y),h.y);y[i]=s;}
DEV D lim(D d,D L,D l,D m){return d*l<0?fmin(L,.5*fabs(l)):fmin(1.5*L,m);}
__global__ void k_move(Model M,Work W,const float2*x,D m,D cx,S small){__shared__ int sh[256];int i=blockIdx.x*256+threadIdx.x,mv=0;if(i<M.n){D dw=x[i].x,dx=x[i].y,L0=lim(dw,W.L0[i],W.l0[i],m),L2=lim(dx,W.L2[i],W.l2[i],m);
  dw=fmin(fmax(dw,-L0),L0);dx=fmin(fmax(dx,-L2),L2);W.L0[i]=L0;W.l0[i]=dw;W.L2[i]=L2;W.l2[i]=dx;D w=W.w[i]-dw,X=W.X[i]-dx;W.w[i]=w;W.X[i]=X;
  W.g[i]=fmin(fmax(X,0.),1-w);W.r[i]=fmax(rssat(M,W.p[i])+cx*fmin(X,0.),0.);mv=fabs(dw)>small||(fabs(dx)>small&&(X>0||X+dx>0));}
  int t=threadIdx.x;sh[t]=mv;__syncthreads();for(int h=128;h;h>>=1){if(t<h)sh[t]+=sh[t+h];__syncthreads();}if(!t&&sh[0])atomicAdd(W.nm,sh[0]);}
// new pressure; the gas of a cell splits again between free and dissolved
__global__ void k_press(Model M,Work W,D dpx,D cx){IDX(M.n)D d=W.cgx[i];if(!isfinite(d))d=0;d=fmin(fmax(d,-dpx),dpx);D p=fmin(fmax(W.p[i]+d,M.plo),M.phi),w=W.w[i],g=W.g[i],rs=W.r[i],rm=rssat(M,p);
  Pvt f=pvt(M,p,fmin(rs,rm));D kp=fmax((1-w-g)*f.bo/f.bg,1e-9),v=g+kp*(rs-rm),X=v>0?v:v/kp/cx;W.p[i]=p;W.X[i]=X;W.g[i]=fmin(fmax(X,0.),1-w);W.r[i]=fmax(rm+cx*fmin(X,0.),0.);}

// conjugate gradients with a two-level preconditioner (pressure_solver.py), single precision; sums in double.
// Each launch does as much as the order of the work allows: twelve launches per iteration.
struct Sys{int n,np,nw,nb,mx;const int *rp,*ci,*c,*wp,*ag;const S *gv,*Dg,*iJ,*i0,*per,*isp,*Ci;S a,b;D*o;};
DEV void blocksum(D*sh,D v,D*o){int t=threadIdx.x;sh[t]=v;__syncthreads();for(int h=128;h;h>>=1){if(t<h)sh[t]+=sh[t+h];__syncthreads();}if(!t)atomicAdd(o,sh[0]);}
DEV S row(const Sys&s,int i,const S*x){S xi=x[i],t=s.Dg[i]*xi;for(int k=s.rp[i];k<s.rp[i+1];k++)t+=s.gv[k]*(xi-x[s.ci[k]]);return t;}
// Dg of a perforated cell already holds its wells
__global__ void k_gv(int nz,const int*ce,const S*G,S*gv){IDX(nz)gv[i]=G[ce[i]>>1];}
// two smoothing steps from q; the second time the sum of r z as well
__global__ void k_cheb(Sys s,const S*q,S*z,const S*r,int add,int to){__shared__ D sh[256];int i=blockIdx.x*256+threadIdx.x;D v=0;
  if(i<s.n){S qi=q[i],d=s.i0[i]*qi,t=s.Dg[i]*d;for(int k=s.rp[i];k<s.rp[i+1];k++){int j=s.ci[k];t+=s.gv[k]*(d-s.i0[j]*q[j]);}
    S u=d+(s.a*d+s.b*s.iJ[i]*(qi-t));if(add){u+=z[i];v=(D)(r[i]*u);}z[i]=u;}
  if(add)blocksum(sh,v,s.o+to);}
__global__ void k_res(Sys s,const S*r,const S*x,S*q){IDX(s.n)q[i]=r[i]-row(s,i,x);}
__global__ void k_rest(Sys s,const S*r,const S*x,S*rc){IDX(s.n)atomicAdd(rc+s.ag[i],r[i]-row(s,i,x));}
__global__ void k_well(Sys s,const S*x,S*q,int coarse){int w=blockIdx.x*64+threadIdx.x;if(w>=s.nw)return;S t=0;for(int k=s.wp[w];k<s.wp[w+1];k++)t+=s.per[k]*x[s.c[k]];t*=s.isp[w];
  for(int k=s.wp[w];k<s.wp[w+1];k++){int c=s.c[k];atomicAdd(q+(coarse?s.ag[c]:c),s.per[k]*t);}}
// A d and the sum of d A d
__global__ void k_ad(Sys s,const S*d,S*q){__shared__ D sh[256];int i=blockIdx.x*256+threadIdx.x;D v=0;if(!i)s.o[4]=0;if(i<s.n){S t=row(s,i,d);q[i]=t;v=(D)(t*d[i]);}blocksum(sh,v,s.o+2);}
__global__ void k_adw(Sys s,const S*d,S*q){int w=blockIdx.x*64+threadIdx.x;if(w>=s.nw)return;S t=0;for(int k=s.wp[w];k<s.wp[w+1];k++)t+=s.per[k]*d[s.c[k]];S u=t*s.isp[w];
  for(int k=s.wp[w];k<s.wp[w+1];k++)atomicAdd(q+s.c[k],-s.per[k]*u);if(t!=0)atomicAdd(s.o+2,-(D)t*u);}
__global__ void k_dense(int n,int mx,const S*C,const S*rc,S*xc){IDX(n)int m=i/mx,r=i%mx;const S*A=C+(size_t)m*mx*mx+(size_t)r*mx;const S*v=rc+m*mx;S t=0;for(int k=0;k<mx;k++)t+=A[k]*v[k];xc[i]=t;}
__global__ void k_prol(Sys s,const S*xc,S*z,S*rc,int to){IDX(s.n)z[i]+=xc[s.ag[i]];if(i<s.nb*s.mx)rc[i]=0;if(!i)s.o[to]=0;}
__global__ void k_cgx(Sys s,int a,const S*d,const S*q,S*x,S*r){__shared__ D sh[256];int i=blockIdx.x*256+threadIdx.x;D v=0;if(i<s.n){S al=(S)(s.o[a]/s.o[2]);x[i]+=al*d[i];S t=r[i]-al*q[i];r[i]=t;v=(D)(t*t);}blocksum(sh,v,s.o+4);}
__global__ void k_cgd(Sys s,int a,int b,const S*z,S*d){IDX(s.n)S be=b<0?0:(S)(s.o[a]/s.o[b]);d[i]=z[i]+(b<0?0:be*d[i]);}
__global__ void k_cg0(Sys s,const S*r,S*x,S*rc){__shared__ D sh[256];int i=blockIdx.x*256+threadIdx.x;D v=0;if(i<s.n){x[i]=0;v=(D)(r[i]*r[i]);}if(i<s.nb*s.mx)rc[i]=0;blocksum(sh,v,s.o+1);}
__global__ void k_o2(D*o){if(!threadIdx.x)o[2]=0;}
__global__ void k_zero(int n,S*x){IDX(n)x[i]=0;}
#define GM(k,cnt,...) k<<<(int)(((long)(cnt)+255)/256),256>>>(__VA_ARGS__)
#define GW(k,...) if(s.nw)k<<<(s.nw+63)/64,64>>>(__VA_ARGS__)
// z = M r and the sum of r z in o[to]
static void prec(const Sys&s,const Work&W,int to){int nc=s.nb*s.mx;
  GM(k_cheb,s.n,s,W.cgr,W.cgz,0,0,0);GM(k_rest,s.n,s,W.cgr,W.cgz,W.rc);GW(k_well,s,W.cgz,W.rc,1);GM(k_dense,nc,nc,s.mx,s.Ci,W.rc,W.xc);GM(k_prol,s.n,s,W.xc,W.cgz,W.rc,to);
  GM(k_res,s.n,s,W.cgr,W.cgz,W.cgq);GW(k_well,s,W.cgz,W.cgq,0);GM(k_cheb,s.n,s,W.cgq,W.cgz,W.cgr,1,to);}
static int pcg(const Sys&s,const Work&W,D tol,int its){D*o=s.o;int i;cudaMemsetAsync(o,0,8*sizeof(D));
  GM(k_cg0,s.n>s.nb*s.mx?s.n:s.nb*s.mx,s,W.cgr,W.cgx,W.rc);prec(s,W,0);GM(k_cgd,s.n,s,0,-1,W.cgz,W.cgd);
  for(i=0;i<its;i++){int A=i&1?3:0,B=i&1?0:3;
    GM(k_ad,s.n,s,W.cgd,W.cgA);GW(k_adw,s,W.cgd,W.cgA);GM(k_cgx,s.n,s,A,W.cgd,W.cgA,W.cgx,W.cgr);
    if(i%3==2){D h[5];cudaMemcpy(h,o,40,cudaMemcpyDeviceToHost);if(!(h[4]>tol*tol*h[1])){i++;break;}}
    prec(s,W,B);k_o2<<<1,1>>>(o);GM(k_cgd,s.n,s,B,A,W.cgz,W.cgd);}
  return i;}
__global__ void k_dw(int np,Work W,const int*c){int i=blockIdx.x*256+threadIdx.x;if(i>=np)return;atomicAdd(W.Dg+c[i],W.per[i]);}

struct Ctx{Model M;Work W;Wells L;Opt O;const D*x[4],*h[3];D dt;int its;};
static bool full;
template<class T>static T*mem(size_t n){void*p=0;if(full||cudaMalloc(&p,(n?n:1)*sizeof(T))){full=true;return 0;}cudaMemset(p,0,(n?n:1)*sizeof(T));return (T*)p;}
static void fluids(Ctx&c,int more){GM(k_props,c.M.n,c.M,c.W,c.h[0],c.h[1],c.h[2],more,c.O.eps,c.dt);}
static void sinks(Ctx&c,int nv,D*rate){const Model&M=c.M;cudaMemsetAsync(c.W.si,0,5*(size_t)M.n*sizeof(D));if(!c.L.nw)return;
  cudaMemsetAsync(c.W.av,0,4*M.nr*sizeof(D));GM(k_avg,M.n,M,c.W);k_wells<<<(c.L.nw*nv+63)/64,64>>>(M,c.W,c.L,nv,rate);}
extern "C"{
void step_free(Ctx*c){Work&W=c->W;void*a[]={W.q,W.v,W.A,W.A0,W.si,W.av,W.fl,W.ut,W.slope,W.on,W.gv,W.p,W.w,W.X,W.g,W.r,W.L0,W.l0,W.L2,W.l2,W.ax,W.rb,W.lo,W.hi,W.x1,W.x2,W.G,W.Dg,W.J,W.iJ,W.i0,W.cgx,W.cgr,W.cgz,W.cgd,W.cgA,W.cgq,W.cgt,W.per,W.isp,W.ww,W.rc,W.xc,W.dot,W.nm};for(void*p:a)cudaFree(p);delete c;}
Ctx*step_new(const Model*m,const Opt*o,int maxp,int maxw,int maxc){full=false;Ctx*c=new Ctx();c->M=*m;c->O=*o;Work&W=c->W;size_t n=m->n,e=m->m;
  W.q=mem<S>(NQ*n);W.v=mem<S>(10*n);W.A=mem<D>(3*n);W.A0=mem<D>(3*n);W.si=mem<D>(5*n);W.av=mem<D>(4*m->nr);W.fl=mem<S>(7*e);W.ut=mem<S>(e);W.slope=mem<S>(n);W.on=mem<D>(3*(size_t)maxp);
  D**d[]={&W.p,&W.w,&W.X,&W.g,&W.r,&W.L0,&W.l0,&W.L2,&W.l2};for(D**p:d)*p=mem<D>(n);
  W.ax=mem<S>(4*e);W.gv=mem<S>(2*e);S**f[]={&W.rb,&W.lo,&W.hi,&W.x1,&W.x2};for(S**p:f)*p=mem<S>(2*n);W.G=mem<S>(e);
  S**g[]={&W.Dg,&W.J,&W.iJ,&W.i0,&W.cgx,&W.cgr,&W.cgz,&W.cgd,&W.cgA,&W.cgq,&W.cgt};for(S**p:g)*p=mem<S>(n);
  W.per=mem<S>(maxp);W.isp=mem<S>(maxw);W.ww=mem<S>(maxw);W.rc=mem<S>(maxc);W.xc=mem<S>(maxc);W.dot=mem<D>(8);W.nm=mem<int>(1);
  if(full){step_free(c);cudaGetLastError();return 0;}return c;}
// x: state at the start; h: largest gas, smallest water plus gas and highest vaporised oil so far; y: first guess
void step_begin(Ctx*c,const Wells*L,D dt,const D**x,const D**h,const D**y){c->L=*L;c->dt=dt;c->its=0;for(int k=0;k<4;k++)c->x[k]=x[k];for(int k=0;k<3;k++)c->h[k]=h[k];
  const Model&M=c->M;GM(k_start,M.n,M,c->W,x[0],x[1],x[2],x[3],h[1],h[2]);GM(k_begin,M.n,M,c->W,y[0],y[1],y[2],y[3],c->O.cx,c->O.lims);GM(k_state,M.n,M,c->W,c->O.cx);}
// balances and pressure system at the present state
void step_system(Ctx*c){const Model&M=c->M;Work&W=c->W;fluids(*c,1);sinks(*c,1,0);GM(k_pflow,M.m,M,W);GM(k_prhs,M.n,M,W,c->dt);
  if(c->L.nw){GM(k_zero,c->L.nw,c->L.nw,W.isp);GM(k_pdiag,c->L.np,c->L.np,M,W,c->L);GM(k_isp,c->L.nw,c->L.nw,W.isp);}}
int step_pressure(Ctx*c,int nb,int mx,const int*ag,const S*Ci){const Model&M=c->M;Work&W=c->W;const S th=1.05f,de=.95f,s1=th/de,rho=1/s1,rn=1/(2*s1-rho);
  GM(k_pinv,M.n,M,W,th);GM(k_gv,2*M.m,2*M.m,M.ce,W.G,W.gv);if(c->L.nw)GM(k_dw,c->L.np,c->L.np,W,c->L.c);
  Sys s={M.n,c->L.np,c->L.nw,nb,mx,M.crow,M.ccol,c->L.c,c->L.wp,ag,W.gv,W.Dg,W.iJ,W.i0,W.per,W.isp,Ci,rn*rho,2*rn/de,W.dot};
  int k=pcg(s,W,c->O.tol,c->O.mx);c->its+=k;GM(k_press,M.n,M,W,c->O.dpx,c->O.cx);return k;}
void step_carry(Ctx*c,int nw){const Model&M=c->M;Work&W=c->W;
  for(int t=0;t<nw;t++){fluids(*c,2);if(!t)GM(k_total,M.m,M,W);sinks(*c,3,0);GM(k_sflow,M.m,M,W,c->O.eps,c->O.cx);GM(k_rows,M.n,M,W,c->dt,c->O.eps,c->O.cx);
    float2*x=(float2*)W.x1,*y=(float2*)W.x2;
#define SW(from,to) GM(k_sweep,M.n,M.n,M.crow,M.ccol,(const float2*)W.ax,(const float2*)W.rb,(const float2*)W.lo,(const float2*)W.hi,(const float2*)(from),to)
    SW(0,x);for(int k=0;k<c->O.lin;k++){SW(x,y);float2*q=x;x=y;y=q;}
    const bool look=c->O.still>0&&t<nw-1;if(look)cudaMemsetAsync(W.nm,0,sizeof(int));GM(k_move,M.n,M,W,x,c->O.lims,c->O.cx,(S)c->O.move);
    if(look){int k=0;cudaMemcpy(&k,W.nm,sizeof(int),cudaMemcpyDeviceToHost);if(k<c->O.still*M.n)break;}}}
// state after the step, and what every well does in it: bottom-hole pressure, water, oil, gas
int step_end(Ctx*c,D**y,D*rate){size_t b=c->M.n*sizeof(D);const Work&W=c->W;const D*s[4]={W.p,W.w,W.g,W.r};for(int k=0;k<4;k++)cudaMemcpyAsync(y[k],s[k],b,cudaMemcpyDeviceToDevice);
  fluids(*c,0);sinks(*c,1,rate);return (int)cudaPeekAtLastError();}
// conductances, diagonal without wells and well terms, for the coarse matrix
void step_coarse(Ctx*c,S*g,S*d,S*per){cudaMemcpyAsync(g,c->W.G,c->M.m*sizeof(S),cudaMemcpyDeviceToDevice);cudaMemcpyAsync(d,c->W.Dg,c->M.n*sizeof(S),cudaMemcpyDeviceToDevice);if(c->L.np)cudaMemcpyAsync(per,c->W.per,c->L.np*sizeof(S),cudaMemcpyDeviceToDevice);}
int step_its(Ctx*c){return c->its;}
}
