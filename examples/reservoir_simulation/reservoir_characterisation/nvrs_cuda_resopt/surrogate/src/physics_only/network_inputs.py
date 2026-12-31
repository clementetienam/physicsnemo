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
"""The rock, the wells and the initial state as input maps of the networks."""
import os
os.environ['PIECES']='1000'
import equation_loss as res
from equation_loss import *
from utils.model_utils import UFNOModel


def prep(R):
    """wells as inputs: rate of the step that ends on the day, and volume so far, both on the cells the wells are open to"""
    if hasattr(R,'wq'):
        return
    U=torch.unique(torch.cat([R.w[k][0] for k in range(NF)]))
    pos=torch.zeros(len(R.z),dtype=torch.long,device=dev)
    pos[U]=torch.arange(len(U),device=dev)
    Q=torch.zeros(NF+1,3,len(U),dtype=torch.float64,device=dev)
    for k in range(NF):
        c,w,wi,q=R.w[k][:4]
        if not len(c):
            continue
        sh=wi/torch.zeros(len(q),dtype=torch.float64,device=dev).index_add(0,w,wi)[w]
        q=q[w]
        inj,gas=q[:,4]>0,q[:,5]>0
        for j,v in enumerate((sh*q[:,3]*(inj&~gas)/500,sh*q[:,3]*(inj&gas)/2e5,sh*(q[:,0]+q[:,1]+q[:,2]*.004)*(~inj)/500)):
            Q[k+1,j].index_add_(0,pos[c],v)
    d=f64(np.r_[0.,np.diff(days)])[:,None,None]
    R.wq=torch.cat([torch.log1p(10*Q.clamp(min=0)),torch.log1p((Q*d).cumsum(0)/100)],1).float()
    R.U=U
    x=start(R)
    R.g0=torch.cat([R.stat,R.grid((x[0]-M.p_scale[0])/M.p_scale[1]),R.grid(x[1]),R.grid(x[2]),R.grid(x[3]/M.rs_scale)],1)
    R.s0=x
    R.X0=torch.where(x[2]>1e-6,x[2],((x[3]-F.rssat(x[0]))/CX).clamp(max=0))
    R.hg=x[2][None].repeat(len(L)-1,1).float()
    R.hw=(x[1]+x[2])[None].repeat(len(L)-1,1).float()
