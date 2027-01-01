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
"""Training on the equations alone, one report step at a time.

Rock, state of day n and wells of step n go in, the state of day n+1 comes out.  The forecast goes into the three black-oil equations; what
is left over is backpropagated, and the walk goes on from the forecast.  No simulated state is used.  Run it through run.py."""
import os,json
from pathlib import Path
os.environ['PIECES']='1000'
from network_inputs import *
from balance import W
import training_log as log
GPUS='1'
NIT=int(os.environ.get('NIT',1))
AMP=float(os.environ.get('AMP',10))
NIN=9+4+6+4+2+3*NLV+(4 if NIT>1 else 0)
torch.manual_seed(1)
DP=float(os.environ.get('DP',10))
DSAT=float(os.environ.get('DSAT',.05))
CAR=int(os.environ.get('CAR',1))
INNER=int(os.environ.get('INNER',1))


def mk(m):
    # a small grid holds fewer Fourier modes
    m=[min(v,(n+kw['padding'])//2+k) for v,n,k in zip(m,(NZ,NX,NY),(0,0,1))]
    u=UFNOModel(NIN,dev,**{**kw,'modes':m}).to(dev)
    q=[q for q in u.modules() if isinstance(q,(torch.nn.Linear,torch.nn.Conv1d,torch.nn.Conv3d))][-1]
    torch.nn.init.zeros_(q.weight)
    torch.nn.init.zeros_(q.bias)
    u.skip=torch.nn.Parameter(torch.zeros(2,NLV,device=dev))
    return u

# pressure, water, gas, oil
NET=torch.nn.ModuleList([mk([8,16,24]),*[mk([8,20,32]) for _ in range(3)]])
if NIT>1 and int(os.environ.get('SKI',1)):
    # correction passes start from taking off the water and the gas a cell has too much under the new pressure; everything else is learned
    with torch.no_grad():
        NET[1].skip[1,0]=NET[2].skip[1,0]=-1.
LAG=int(os.environ.get('LAG',1))


def ps(x,y):
    """what the pressure equation is written with: the forecast pressure and the fluids at the start of the step (dissolved gas follows the pressure), the usual order of a sequential simulator.
    With the network's own gas in it, a wrong amount of dissolved gas could stand in for a pressure change: volumes balance, masses do not"""
    if not LAG:
        return (y[0],*[v.detach() for v in y[1:4]])
    return y[0],x[1],x[2],torch.minimum(x[3],F.rssat(y[0]))

CLEAN=int(os.environ.get('CLEAN',1))


def fl(R,p,y):
    """what the water and gas equations are written with: the forecast water and gas, moved by the forecast pressure less the error the pressure equation has just read in every cell.
    A hundredth of a bar of noise between neighbours is nothing for the pressure and a great deal for the flow"""
    if not (CLEAN and WF):
        return p,y[1],y[2],R.rsd
    q=(p-R.EF).clamp(PLO,PHI)
    return q,y[1],y[2],torch.where(y[2].detach()>1e-6,F.rssat(q),torch.minimum(R.rsd,F.rssat(q)))


def flash(b,p,h):
    """the gas variable if every cell keeps the gas it has while its pressure goes to p: dissolved gas stays constant until the bubble point, below it the gas that comes out is free gas, and free gas dissolves again when the pressure rises"""
    p=p.detach()
    q=F.props(p,b[1],b[2],torch.minimum(b[3],F.rssat(p)),*h)
    kp=((1-b[1]-b[2])*q['bo']/q['bg']).clamp(min=1e-9)
    f=b[2]+kp*(b[3]-F.rssat(p))
    return torch.where(f>0,f,f/kp/CX)


@torch.no_grad()
def leftover_now(R,x,n,yk=None):
    """what the three equations leave over if nothing changes in this step, cell to compartment, in bar and in saturation: an input, not a target"""
    z=x if yk is None else yk
    equation_loss(R,x,ps(x,z),n,'')
    Ep=[e[0] for e in R.E]
    fl=R.fl
    if yk is not None:
        equation_loss(R,x,z[:4],n,'')
        R.fl=fl
    R.E=[(a,*e[1:]) for a,e in zip(Ep,R.E)]
    mp=[None]+[l[0] for l in levels(R)]
    f=lambda j,c:torch.stack([(e[j] if q is None else e[j][q]).clamp(-c,c) for e,q in zip(R.E,mp)])
    return f(0,5.),f(1,.05),f(2,.05)

OPW=int(os.environ.get('OPW',1))


def wide(o):
    """most cells move by a ten-thousandth of the pore volume and a few by a tenth: a power of the network's output covers both ends"""
    return o if OPW==1 else o*(o.abs()+.02)**(OPW-1)


over_batch=lambda v,rocks:v      # several GPUs: the mean over the rocks of all of them (train_parallel.py)


def step(R,x,n,yk=None,k=0):
    """pass 0 predicts the step; pass k takes the forecast yk, reads what the three equations still leave over, and predicts a correction on the scale of that leftover"""
    b=yk or (*x[:4],1-x[1]-x[2])
    dt=days[n+1]-days[n]
    one=torch.ones(R.n,1,NZ,NX,NY,device=dev)
    g=torch.zeros(6,R.n*NX*NY*NZ,device=dev)
    g[:,R.idx[R.U]]=R.wq[n+1]
    X0=torch.where(b[2]>1e-6,b[2],((b[3]-F.rssat(b[0]))/CX).clamp(max=0))
    ef=leftover_now(R,x,n,yk)
    rm=[v.sqrt().clamp(min=1e-7) for v in over_batch(torch.stack([e.pow(2).mean(1) for e in ef]),R.n)]
    ge=torch.zeros(3*NLV,R.n*NX*NY*NZ,device=dev)
    ge[:,R.idx]=torch.cat([e/v[:,None] for e,v in zip(ef,rm)] if k else [ef[0],ef[1]/.01,ef[2]/.01]).float().clamp(-10,10)
    I=torch.cat([R.g0,ge.reshape(3*NLV,R.n,NZ,NX,NY).transpose(0,1),g.reshape(6,R.n,NZ,NX,NY).transpose(0,1),R.grid((x[0]-M.p_scale[0])/M.p_scale[1]),R.grid(x[1]),R.grid(x[2]),R.grid(x[3]/M.rs_scale),one*dt/30,one*days[n+1]/days[-1]],1)
    s=dt/30
    if NIT>1:
        I=torch.cat([R.grid((b[0]-x[0])/10),R.grid((b[1]-x[1])/.05),R.grid((b[2]-x[2])/.05),one*k/NIT,I],1)
    ap,aw,ag=[min(float(AMP*v.pow(2).mean().sqrt()),c*s) for v,c in zip(rm,(DP,DSAT,DSAT))] if k else (DP*s,DSAT*s,DSAT*s)
    o=[2*torch.tanh(R.cells(m(I).reshape(R.n,1,NZ,NX,NY)).double()/2) for m in NET]
    sk=[(q.skip[min(k,1)].double()[:,None]*e).sum(0) for q,e in zip(NET,ef)]
    P,W_=b[0]+ap*o[0]+sk[0],b[1]+aw*wide(o[1])+sk[1]
    p=P.clamp(PLO,PHI)
    X=flash(b,p,x[4])+ag*wide(o[2])+sk[2]
    sw=torch.minimum(torch.maximum(W_,F.a.swl*.999),torch.ones_like(W_))
    sg=torch.minimum(X.clamp(min=0),1-sw)
    rs=(F.rssat(p)+CX*X.clamp(max=0)).clamp(min=0)
    so=b[4]+max(aw,ag)*o[3]
    R.rsd=(F.rssat(p.detach())+CX*X.clamp(max=0)).clamp(min=0)
    return (p,sw,sg,rs,so),((P-p)/10).pow(2).mean()+((W_-sw)/.03).pow(2).mean()+((X.clamp(min=0)-sg)/.03).pow(2).mean()+((so+sw.detach()+sg.detach()-1)/.03).abs().mean()

NONET=int(os.environ.get('NONET',0))


def held(R,r,q,m,n):
    """what a whole part has gained of each component, summed as mass, and the same as volume: converted once, with the average fluids of the part.  Zero exactly when water, oil and gas all balance.  Converting storage cell by cell instead reads the shrinking of gas that dissolves on its way as missing volume, also for a perfect answer"""
    S=lambda t:torch.zeros(n,dtype=torch.float64,device=dev).index_add(0,m,t)
    V=S(R.pv)
    a={b:S(q[b]*R.pv)/V for b in ('bw','bo','bg','rs','rv')}
    M=[S(t) for t in r]
    return M,vol(M,a),M[2]-a['rs']*M[1]

FIX=int(os.environ.get('FIX',0))
FIT=int(os.environ.get('FIT',2))


@torch.no_grad()
def conserve(R,x,y,n):
    """every closed part of the reservoir keeps its volume (FIX 2), water and gas (FIX 1): what a forecast has gained or lost over a whole part is given back to the cells whose own balance is out in that direction, in proportion.  Uses the leftover of the equations only; no matrix, no simulator, no data"""
    p,w,g,rs=(v.detach().clone() for v in y[:4])
    m,nc,_=levels(R)[-1]
    S=lambda t:torch.zeros(nc,dtype=torch.float64,device=dev).index_add(0,m,t)
    hold=getattr(R,'carry',None),getattr(R,'fl',None)
    R.carry=None
    if 1<FIX<4:
        equation_loss(R,x,ps(x,(p,)),n,'')
        r_,q_,qd,D=R.last[:4]
        p=(p-(summed(R,r_,qd,m,nc)[0]/S(D)).clamp(-20,20)[m]).clamp(PLO,PHI)
    X=torch.where(g>1e-6,g,((rs-F.rssat(y[0].detach()))/CX).clamp(max=0))
    st=lambda: (torch.minimum(X.clamp(min=0),1-w),(F.rssat(p)+CX*X.clamp(max=0)).clamp(min=0))
    for _ in range(FIT):
        # with the fluids of the forecast itself, so that oil, which fills the rest of the pores, is kept as well
        if FIX>2:
            g,rs=st()
            equation_loss(R,x,(p,w,g,rs),n,'')
            r_,q_,qd,D=R.last[:4]
            p=(p-((held(R,r_,qd,m,nc)[1] if FIX>3 else summed(R,r_,qd,m,nc)[0])/S(D)).clamp(-20,20)[m]).clamp(PLO,PHI)
        g,rs=st()
        equation_loss(R,x,(p,w,g,rs),n,'s')
        r_,q_,qd,D,_g,_a,dt=R.last
        Vw,Vg=R.pv*qd['bw']/dt,R.pv*qd['bg']/dt
        for it,(r1,V,tot) in enumerate(((r_[0],Vw,S(r_[0])),(r_[2]-qd['rs']*r_[1],Vg,held(R,r_,qd,m,nc)[2] if FIX>3 else summed(R,r_,qd,m,nc)[1]))):
            if FIX>4:
                # first the cells whose own balance is out, as far as they have room (a cell full of water cannot take more); what is still over goes where oil has too much (or too little) of its own balance: water stands where oil has left
                u=-torch.sign(tot)[m]
                hi=.2*torch.ones_like(w)
                room=torch.where(u>0,(1-w if it==0 else 1-w-X.clamp(min=0)),(w-F.a.swl if it==0 else hi)).clamp(min=0).minimum(hi)
                rem=tot.abs().clone()
                d=torch.zeros_like(w)
                for q1,cap in ((-u*r1,1.),(-u*r1,1.),(u*r_[1]/qd['bo']*(qd['bw'] if it==0 else qd['bg']),1e9),(u*r_[1]/qd['bo']*(qd['bw'] if it==0 else qd['bg']),1e9),(u*r_[1]/qd['bo']*(qd['bw'] if it==0 else qd['bg']),1e9)):
                    e=q1.clamp(min=0)*(room-d>1e-9)
                    a=(rem/S(e).clamp(min=1e-12)).clamp(max=cap)
                    h=torch.minimum(a[m]*e/V,room-d)
                    d=d+h
                    rem=(rem-S(h*V)).clamp(min=0)
                d=u*d
            else:
                sg=torch.sign(tot)
                e=(sg[m]*r1).clamp(min=0)
                a=(tot.abs()/S(e).clamp(min=1e-12)).clamp(max=1)
                d=-(sg*a)[m]*e/V
            if it==0:
                w=torch.minimum(torch.maximum(w+d.clamp(-.2,.2),F.a.swl*.999),torch.ones_like(w))
            else:
                X=X+d.clamp(-.2,.2)
    g,rs=st()
    R.carry,R.fl=hold
    return p,w,g,rs,1-w-g


@torch.no_grad()
def walk(R,names,last):
    """forecast of the check rocks with the networks alone, scored against NVRS-CUDA.  Read after an epoch, never used in training"""
    from states import read,score
    prep(R)
    F.a=R.Fa
    x=start(R)
    K=[n for n in L[1:] if n<=last]
    P=[]
    for n in range(last):
        y=None
        for k in range(NIT):
            y=step(R,x,n,y,k)[0]
        if FIX:
            y=conserve(R,x,y,n)
        x=nxt(x,y)
        if n+1 in K:
            P.append([v.cpu().numpy() for v in y[:3]])
    for m,nm in enumerate(names):
        s=slice(int(R.off[m]),int(R.off[m+1]))
        score(nm,[np.stack([q[i][s] for q in P]) for i in range(3)],K)


def main(rank=0,world=1,share=None,total=None):
    """on several GPUs (train_parallel.py) every process takes its part of each batch and `share` adds the gradients up"""
    t0=time.time()
    names=os.environ.get('ROCKS')
    names=names.split(',') if names else [f't{i:03d}' for i in range(NTR)]
    tr=[RockData(f'{H}/rocks/{n}') for n in names]
    nb=math.ceil(len(tr)/BS)
    if min(BS,len(tr)-(nb-1)*BS)<world:
        sys.exit(f'{world} GPUs for batches of {min(BS,len(tr)-(nb-1)*BS)} rocks: every GPU needs at least one. Use fewer GPUs, or a larger physics_only.batch')
    kept={}
    SAVE,saved=60*float(os.environ.get('SAVE_MIN',0)),time.time()
    LAST=int(os.environ.get('HZ',M.steps))
    G0=int(os.environ.get('G0',24))
    GROW=float(os.environ.get('GROW',.4))
    hz=lambda e:min(LAST,int(G0+(LAST-G0)*min(1,e/max(1,GROW*EP))))
    tot=sum(hz(e) for e in range(EP))*nb*INNER*NIT
    STOP_=min(EP,int(os.environ.get('STOP',EP)))
    # updates of the stages after this one, for the time left: batches, epochs, epochs run, first steps, share of the epochs in which they grow, updates per step
    later=sum(sum(min(M.steps,int(g+(M.steps-g)*min(1,e/max(1,w*n)))) for e in range(s))*b*i*NIT for b,n,s,g,w,i in json.loads(os.environ.get('LATER','[]')))
    par=[*NET.parameters()]
    sp=[q.skip for q in NET]
    opt=torch.optim.AdamW([dict(params=[p for q in NET for m_,p in q.named_parameters() if m_!='skip']),dict(params=sp)],LR,weight_decay=1e-5,fused=True)
    sch=torch.optim.lr_scheduler.OneCycleLR(opt,[LR,float(os.environ.get('LRSK',1e-2))],total_steps=tot+1,pct_start=float(os.environ.get('PCT','.05')))
    e0=0
    ck=O+'/last.pth'
    EV=int(os.environ.get('EVAL',5))
    vn=[v for v in os.environ.get('VAL','').split(',') if v]
    came='new networks'
    if os.environ.get('INIT'):
        NET.load_state_dict(torch.load(os.environ['INIT'],map_location=dev,weights_only=False)['n'])
        came=f"the networks of {os.path.basename(os.path.dirname(os.environ['INIT']))}"
    if os.path.exists(ck):
        c=torch.load(ck,map_location=dev,weights_only=False)
        NET.load_state_dict(c['n'])
        opt.load_state_dict(c['o'])
        sch.load_state_dict(c['l'])
        e0=c['e']
        came=f'epoch {e0}, where this stage stopped'
    VR=Batch([RockData(f'{H}/rocks/{n}') for n in vn]) if vn else None
    before_,all_=int(os.environ.get('EPOCHS_BEFORE',0)),int(os.environ.get('EPOCHS_ALL',STOP_))
    hist=Path(O)/'history.csv'
    if not rank:
        if not e0:
            hist.unlink(missing_ok=True)
        log.setup('Training set-up',[('GPUs',GPUS),('training rocks',len(tr)),('rocks per batch',min(BS,len(tr))),
            ('learns from','the oil, water and gas equations; no simulator runs'),
            ('report steps',f'1 to {hz(e0)}, growing to {hz(STOP_-1)}' if hz(e0)<hz(STOP_-1) else f'1 to {hz(e0)}'),
            ('learning rate',f'{LR:.3e}, one cycle'),('epochs',f'{before_+e0+1} to {before_+STOP_} of {all_}'),
            ('updates',f'{sum(hz(e) for e in range(e0,STOP_))*nb*INNER*NIT:,}'),
            ('gradient clipping','norm capped at 1'),('starts from',came),('checkpoint',ck)])
    last_loss=None
    for e in range(e0,EP):
        NET.train()
        te=time.time()
        epoch_means=[]
        PL=[]
        bad=0
        order=rng.permutation(len(tr))
        h=hz(e)
        full,at,half=h*nb*INNER*NIT,0,None
        for b in range(0,len(tr),BS):
            whole=order[b:b+BS] if len(tr)>BS else np.arange(len(tr))
            mine=tuple(int(i) for i in whole[rank::world])
            R=kept.get(mine) or Batch([tr[i] for i in mine])
            if len(mine)==1 or len(tr)<=BS:       # the same batch comes back in the next epoch
                kept[mine]=R
            prep(R)
            F.a=R.Fa
            x=start(R)
            R.carry=[torch.zeros(levels(R)[-1][1],dtype=torch.float64,device=dev) for _ in range(3)] if CAR else None
            for n in range(h):
                for q_ in range(INNER*NIT):
                    # pressure equation -> pressure network; water and gas equations -> saturation networks
                    k=q_%NIT
                    y,out=step(R,x,n,yk if k else None,k)
                    yk=tuple(v.detach() for v in y)
                    d=[v.detach() for v in y[:4]]
                    lp,m=equation_loss(R,x,ps(x,y),n,'p')
                    ls,_=equation_loss(R,x,fl(R,d[0],y),n,'s')
                    l=lp+ls
                    with torch.no_grad():             # the gas part of ls, for the log
                        lg=sum(w_*hs(t[2],c_,l_) for l_,(w_,t,c_) in enumerate(zip(WL,R.E,SSL)))
                        if WNW>0 and n in R.__dict__.get('near',{}):
                            lg=lg+WNW*TF.smooth_l1_loss(R.E[0][2][R.near[n]]/SW_,torch.zeros_like(R.E[0][2][R.near[n]]))
                    opt.zero_grad()
                    (l+out).backward()
                    if share:
                        share(NET,len(mine)/len(whole))
                    g=sum(torch.nn.utils.clip_grad_norm_(q.parameters(),1.) for q in NET)
                    PL.append((float(lp.detach()),float(ls.detach()),float(lg)))
                    if torch.isfinite(g):
                        opt.step()
                    else:
                        bad+=1
                    sch.step()
                    at+=1
                    if at==full//2:
                        half=time.time()           # the first half of an epoch may compile
                cn=R.cnew if CAR else None
                x=nxt(x,conserve(R,x,y,n) if FIX else y)
                epoch_means.append([float(l.detach()),*m])
                R.carry=cn
                if m[NLV-1]>15:
                    log.info(f'STOPPED in epoch {before_+e+1}, step {n+1}: a compartment is out by {m[NLV-1]:.0f} bar')
                    sys.exit(3)
        epoch_means,PL=np.mean(epoch_means,0),np.mean(PL,0)
        over=torch.tensor([time.time()-t0>LIM],dtype=torch.float64,device=dev)
        if total:                                 # the same numbers and the same decision to stop on every GPU
            epoch_means,PL=(total(f64(v)).cpu().numpy()/world for v in (epoch_means,PL))
            over=total(over)
        took,each=time.time()-te,(time.time()-half)/max(1,full-full//2)
        left=(sum(hz(v) for v in range(e+1,STOP_))*nb*INNER*NIT+later)*each
        if not rank:
            log.epoch(hist,before_+e+1,all_,{'training_physics_pressure_loss':PL[0],'training_physics_water_loss':PL[1]-PL[2],'training_physics_gas_loss':PL[2],
                'Learning Rate - pressure':opt.param_groups[0]['lr'],'Learning Rate - saturation':opt.param_groups[0]['lr'],'training_loss':PL[0]+PL[1],
                'grad steps non-finite':float(bad),'grad steps total':float(full)},h,days[h],took,left,
                {f'{q}_level{v}':epoch_means[1+i*NLV+v] for i,q in enumerate(('pressure_bar','water','gas')) for v in range(NLV)}|{'gpu_gb':torch.cuda.max_memory_allocated()/1e9},last_loss)
        last_loss=PL[0]+PL[1]
        last=e+1>=min(EP,int(os.environ.get('STOP',EP))) or float(over)>0
        if (e+1)%EV==0 or last:
            NET.eval()
            if rank:
                if last:
                    break
                continue
            VR and walk(VR,vn,h)
            if not last and time.time()-saved<SAVE:    # 7 GB with the optimiser: not after every short epoch
                continue
            saved=time.time()
            torch.save(dict(n=NET.state_dict(),e=e+1) if e+1>=min(EP,int(os.environ.get('STOP',EP))) or os.environ.get('CKO','0')=='0' else dict(n=NET.state_dict(),o=opt.state_dict(),l=sch.state_dict(),e=e+1),ck+'.tmp')
            os.replace(ck+'.tmp',ck)
        if last:
            if e+1>=int(os.environ.get('STOP',EP)):
                open(O+'/finished','w').close()
            break

if __name__=='__main__':
    main()
