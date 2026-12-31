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
#include "cpgrid.hpp"
#include "schedule.hpp"
#include <cstdio>
#include <cmath>
#include <string>
using namespace nvrs;
int main(int c,char**v){
  CornerPointGrid g; g.read_props_arrays=true; g.read_grdecl(v[1]); g.build(); std::string p=v[2];
  FILE*f=fopen((p+"_cells.f64").c_str(),"wb");
  for(int a=0;a<g.n_active();++a){double r[10]={(double)g.global_of_active(a),g.depth[a],g.porv[a],g.permx[a],g.permy[a],g.permz[a],g.dx[a],g.dy[a],g.dz[a],g.ntg[a]};fwrite(r,8,10,f);} fclose(f);
  f=fopen((p+"_conns.f64").c_str(),"wb");
  for(auto&k:g.conns){double r[5]={(double)k.a,(double)k.b,k.trans,(double)k.dir,k.threshold};fwrite(r,8,5,f);} fclose(f);
  if(c>3){Schedule sc; sc.read(v[1]); sc.resolve(g); auto nm=sc.well_names(); FILE*n=fopen((p+"_wells.txt").c_str(),"w"); for(auto&x:nm)fprintf(n,"%s\n",x.c_str()); fprintf(n,"DAYS"); for(int q=0;q<sc.n_steps();++q)fprintf(n," %g",sc.step(q).day); fprintf(n,"\n"); fclose(n);
   FILE*h=fopen((p+"_sched.f64").c_str(),"wb");
   for(int q=0;q<sc.n_steps();++q)for(auto&w:sc.step(q).wells){int id=-1;for(size_t i=0;i<nm.size();++i)if(nm[i]==w.name)id=i; auto&t=w.state;
     for(auto&m:w.completions){double r[15]={(double)q,(double)id,(double)(t.type==WellType::Injector),(double)(int)t.inj_phase,(double)(int)t.mode,(double)t.open,t.orat,t.wrat,t.grat,t.surface_rate,(double)m.cell,m.wi,(double)m.open,t.efficiency,(double)t.historical};fwrite(r,8,15,h);}} fclose(h);}
  printf("%s",g.summary().c_str()); printf("units %d\n",(int)g.units()); return 0;}
