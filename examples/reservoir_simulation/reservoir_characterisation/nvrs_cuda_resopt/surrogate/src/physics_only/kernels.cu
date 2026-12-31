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
// flow sweeps and preconditioned conjugate gradients as plain kernel launches; same arithmetic as lin2 and PSys.solve in Python
#include <cuda_runtime.h>
#include <cstdint>
typedef double D; typedef const double* CD; typedef const int* CI;
static inline int gr(long n){return (int)((n+255)/256);}
__global__ void k_clampcopy(int n,CD b,CD lo,CD hi,D*x){int i=blockIdx.x*256+threadIdx.x;if(i<n)x[i]=fmin(fmax(b[i],lo[i]),hi[i]);}
__global__ void k_sweep(int n,CI rp,CI ci,CD v,CD b,CD lo,CD hi,CD x,D*y){int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;D s=b[i];for(int k=rp[i];k<rp[i+1];k++)s+=v[k]*x[ci[k]];y[i]=fmin(fmax(s,lo[i]),hi[i]);}
extern "C" int sweeps(int n,CI rp,CI ci,CD v,CD b,CD lo,CD hi,D*x,D*y,int N){
  k_clampcopy<<<gr(n),256>>>(n,b,lo,hi,x);for(int s=0;s<N;s++){k_sweep<<<gr(n),256>>>(n,rp,ci,v,b,lo,hi,x,y);D*t=x;x=y;y=t;}return cudaPeekAtLastError();}
struct Sys{int n,np,nw,nb,mx;CI rp,ci,c,wl,ag;CD v,J,iJ,i0,per,sp,Ci;D a,b;};
#define I int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;
__device__ D row(const Sys&s,int i,CD x){D t=0;for(int k=s.rp[i];k<s.rp[i+1];k++)t+=s.v[k]*x[s.ci[k]];return s.J[i]*x[i]-t;}
__global__ void k_scale(int n,CD i0,CD r,D*d){I d[i]=r[i]*i0[i];}
// z = (1+a) d + b iJ (r - A0 d), added to z when add
__global__ void k_cheb(int n,Sys s,CD r,CD d,D*z,int add){I D t=d[i]+(s.a*d[i]+s.b*s.iJ[i]*(r[i]-row(s,i,d)));z[i]=add?z[i]+t:t;}
__global__ void k_res(int n,Sys s,CD r,CD x,D*q){I D t=row(s,i,x);q[i]=r?r[i]-t:t;}
__global__ void k_zero(int n,D*x){I x[i]=0;}
__global__ void k_w1(int n,Sys s,CD x,D*w){I atomicAdd(w+s.wl[i],s.per[i]*x[s.c[i]]);}
__global__ void k_w2(int n,Sys s,CD w,D sg,D*q){I atomicAdd(q+s.c[i],sg*s.per[i]*w[s.wl[i]]/s.sp[s.wl[i]]);}
__global__ void k_rest(int n,CI ag,CD q,D*rc){I atomicAdd(rc+ag[i],q[i]);}
__global__ void k_dense(int n,int mx,CD C,CD rc,D*xc){I int m=i/mx,r=i%mx;CD M=C+(size_t)m*mx*mx;D t=0;for(int k=0;k<mx;k++)t+=M[(size_t)k*mx+r]*rc[m*mx+k];xc[i]=t;}
__global__ void k_prol(int n,CI ag,CD xc,D*z){I z[i]+=xc[ag[i]];}
__global__ void k_dot(int n,CD a,CD b,D*o){__shared__ D sh[256];int i=blockIdx.x*256+threadIdx.x;sh[threadIdx.x]=i<n?a[i]*b[i]:0;__syncthreads();for(int h=128;h;h>>=1){if(threadIdx.x<h)sh[threadIdx.x]+=sh[threadIdx.x+h];__syncthreads();}if(!threadIdx.x)atomicAdd(o,sh[0]);}
__global__ void k_upd(int n,CD S,int a,int b,CD d,CD Ad,D*x,D*r){I D al=S[a]/S[b];x[i]+=al*d[i];r[i]-=al*Ad[i];}
__global__ void k_dir(int n,CD S,int a,int b,CD z,D*d){I d[i]=z[i]+S[a]/S[b]*d[i];}
#define L(k,n,...) k<<<gr(n),256>>>(n,__VA_ARGS__)
static void wells(const Sys&s,CD x,D sg,D*q,D*w){if(!s.nw)return;L(k_zero,s.nw,w);L(k_w1,s.np,s,x,w);L(k_w2,s.np,s,w,sg,q);}
// work: q,t (n) rc,xc (nb*mx) w (nw)
static void prec(const Sys&s,CD r,D*z,D*q,D*t,D*rc,D*xc,D*w){int nc=s.nb*s.mx;
  L(k_scale,s.n,s.i0,r,t);L(k_cheb,s.n,s,r,t,z,0);L(k_res,s.n,s,r,z,q);wells(s,z,1,q,w);
  L(k_zero,nc,rc);L(k_rest,s.n,s.ag,q,rc);L(k_dense,nc,s.mx,s.Ci,rc,xc);L(k_prol,s.n,s.ag,xc,z);
  L(k_res,s.n,s,r,z,q);wells(s,z,1,q,w);L(k_scale,s.n,s.i0,q,t);L(k_cheb,s.n,s,q,t,z,1);}
// r holds -v on entry, x receives the solution; W: 5n + 2*nb*mx + nw + 64 doubles
extern "C" int pcg(int n,int np,int nw,int nb,int mx,CI rp,CI ci,CD v,CD J,CD iJ,CD i0,CI c,CI wl,CD per,CD sp,CI ag,CD Ci,D a,D b,D*x,D*r,D*W,D tol,int its){
  Sys s={n,np,nw,nb,mx,rp,ci,c,wl,ag,v,J,iJ,i0,per,sp,Ci,a,b};D*z=W,*d=W+n,*Ad=W+2L*n,*q=W+3L*n,*t=W+4L*n,*rc=W+5L*n,*xc=rc+(long)nb*mx,*w=xc+(long)nb*mx,*S=w+nw;
  L(k_zero,64,S);L(k_zero,n,x);prec(s,r,z,q,t,rc,xc,w);cudaMemcpyAsync(d,z,n*8L,cudaMemcpyDeviceToDevice);L(k_dot,n,r,z,S+0);L(k_dot,n,r,r,S+1);int i;
  for(i=0;i<its;i++){int cur=i&1,nx=1-cur;D*rz=S+(cur?3:0);(void)nx;int A=cur?3:0,B=cur?0:3;
    L(k_zero,1,S+2);L(k_res,n,s,(CD)0,d,Ad);wells(s,d,-1,Ad,w);L(k_dot,n,d,Ad,S+2);L(k_upd,n,S,A,2,d,Ad,x,r);
    if(i%6==5){D h[2];L(k_zero,1,S+4);L(k_dot,n,r,r,S+4);cudaMemcpy(h,S+4,8,cudaMemcpyDeviceToHost);cudaMemcpy(h+1,S+1,8,cudaMemcpyDeviceToHost);if(h[0]<tol*tol*h[1]){i++;break;}}
    prec(s,r,z,q,t,rc,xc,w);L(k_zero,1,S+B);L(k_dot,n,r,z,S+B);L(k_dir,n,S,B,A,z,d);}
  int e=cudaPeekAtLastError();return e?-e:i;}
