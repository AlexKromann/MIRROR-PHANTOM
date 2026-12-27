"""Phase 5C event-resolved coupled solver. Historical model and law unchanged."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
import json,hashlib
import numpy as np
import mujoco as mj
from scipy.integrate import solve_ivp
from src.p5b_lab.model import Case,parameters,initial,voltage,external,ReferenceRigid,independent_terms
from src.p5_lab.rigid import model_for
from src.p5_lab.drive import mesh,friction,resistance

PROTOCOL=Path(__file__).resolve().parents[2]/"experiments/p5-3-protocol.json"
P=json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
def verify_protocol():
    h=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    assert h==PROTOCOL.with_suffix(".sha256").read_text().strip()
    return h

def classify(y,n,gap):
    q,v,s,w,_,_=y[:6*n].reshape(6,n);delta=s-q
    return np.where(delta>gap,1,np.where(delta<-gap,-1,0)).astype(int)

def branch_mesh(delta,rate,mode,p):
    # Within a geometric side, extend only for trial integrator stages.
    # Stop accepted trajectory at geometric root. Continuous force clipping retained.
    signed_pen=mode*delta-p.gap
    tau=mode*np.maximum(0.,p.stiffness*signed_pen+p.mesh_damping*mode*rate)
    pen=np.where(mode==0,0.,signed_pen)
    loss=tau*rate-p.stiffness*pen*mode*rate
    return tau,loss

class MuJoCoRHS:
    def __init__(self,c):
        self.c=c;self.nominal,self.arm,self.p=parameters(c)
        self.model=model_for(self.arm,.00025);self.data=mj.MjData(self.model);self.n=c.n
        self.evaluations=0
    def __call__(self,t,y,mode=None):
        self.evaluations+=1
        if self.evaluations>400000:raise RuntimeError("finite solver evaluation budget exceeded")
        n=self.n;p=self.p;c=self.c;d=self.data
        q,v,s,w,i,T=y[:6*n].reshape(6,n)
        if mode is None:tau,_,loss=mesh(s-q,w-v,p)
        else:tau,loss=branch_mesh(s-q,w-v,mode,p)
        F=external(t,c);V=voltage(t,c);B=self.arm.tip_jac(q)
        d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=tau;d.qfrc_applied[:]=B.T@F
        mj.mj_forward(self.model,d)
        drag=friction(w,p);R=resistance(T,p)
        electrical=(V-R*i-p.gain*w)/p.inductance
        motor=(p.gain*i-tau-drag)/p.inertia
        temp=(R*i*i-(T-p.ambient)/p.thermal_resistance)/p.thermal_capacity
        source=float(V@i+F@(B@v));loss_rate=float(np.sum(R*i*i)+drag@w+np.asarray(self.arm.damping)@(v*v)+loss.sum())
        return np.r_[v,d.qacc.copy(),w,motor,electrical,temp,source,loss_rate,abs(source)]
    def observe(self,t,y):
        n=self.n;p=self.p;c=self.c;d=self.data
        q,v,s,w,i,T=y[:6*n].reshape(6,n);tau,U,_=mesh(s-q,w-v,p);F=external(t,c);V=voltage(t,c);ext=self.arm.tip_jac(q).T@F
        d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=tau;d.qfrc_applied[:]=ext;mj.mj_forward(self.model,d);a=d.qacc.copy();mj.mj_energyPos(self.model,d);mj.mj_energyVel(self.model,d)
        E=np.array([d.energy.sum(),.5*p.inertia*(w@w),.5*p.inductance*(i@i),U.sum()])
        return dict(q=q.copy(),v=v.copy(),a=a,rotor=s.copy(),rotor_velocity=w.copy(),current=i.copy(),temperature=T.copy(),voltage=V,delivered=tau,proxy=p.gain*i,external=ext,force=F,energy_parts=E)

def run(c,duration=.4,sample=.001,method="DOP853",segmented=True,rtol=None,atol=None,max_step=None):
    rhs=MuJoCoRHS(c);n=c.n;p=rhs.p
    cfg=P["numerical"];rtol=cfg["candidate_rtol"] if rtol is None else rtol;atol=cfg["candidate_atol"] if atol is None else atol;max_step=cfg["candidate_max_step_s"] if max_step is None else max_step
    times=np.linspace(0,duration,round(duration/sample)+1)
    y0=np.r_[*initial(c),0.,0.,0.];start=perf_counter()
    events=[];nodes=0;mode_violations=0;roots=0;nudges=0;segments=[]
    if not segmented or p.gap==0:
        sol=solve_ivp(rhs,(0,duration),y0,t_eval=times,method=method,rtol=rtol,atol=atol,max_step=max_step)
        if not sol.success or sol.y.shape[1]!=len(times):raise RuntimeError(sol.message)
        states=sol.y.T;nodes=len(sol.t);actual_segmented=False
    else:
        actual_segmented=True;t=0.;y=y0.copy();mode=classify(y,n,p.gap)
        states=np.empty((len(times),len(y)));pos=0
        while t<duration-1e-13:
            if roots>10000:raise RuntimeError("event budget exceeded")
            ev=[];keys=[]
            for j in range(n):
                sides=(1,-1) if mode[j]==0 else (int(mode[j]),)
                for side in sides:
                    entering=mode[j]==0
                    def event(time,z,j=j,side=side):
                        return side*(z[2*n+j]-z[j])-p.gap
                    event.direction=1 if entering else -1;event.terminal=True
                    ev.append(event);keys.append((j,side,entering))
            sol=solve_ivp(lambda tt,z:rhs(tt,z,mode),(t,duration),y,method=method,rtol=rtol,atol=atol,max_step=max_step,dense_output=True,events=ev)
            if not sol.success:raise RuntimeError(sol.message)
            end=float(sol.t[-1]);last=sol.y[:,-1].copy()
            if end<t:raise RuntimeError("nonmonotone solver")
            nodes+=len(sol.t);segments.append((t,end,mode.tolist()))
            # Inspect accepted nodes and their midpoints for missed branch switches.
            internal=np.r_[sol.t,(sol.t[:-1]+sol.t[1:])/2];check=sol.sol(internal)
            delta=check[2*n:3*n]-check[:n]
            mismatch=np.where(mode[:,None]==0,abs(delta)>p.gap+2e-9,mode[:,None]*delta<p.gap-2e-9)
            mode_violations+=int(mismatch.sum())
            stop=int(np.searchsorted(times,end+1e-13,side="right"))
            if stop>pos:states[pos:stop]=sol.sol(times[pos:stop]).T;pos=stop
            if end>=duration-1e-13:break
            hit=[j for j,a in enumerate(sol.t_events) if len(a)]
            if not hit:raise RuntimeError("segmented solver ended without event")
            roots+=1;old=mode.copy()
            for k in hit:
                j,side,entering=keys[k];mode[j]=side if entering else 0
            # Resolve coincident roots from geometry and directional velocity.
            delta=last[2*n:3*n]-last[:n];rate=last[3*n:4*n]-last[n:2*n]
            for j in range(n):
                if abs(abs(delta[j])-p.gap)<=2e-10 and abs(rate[j])>1e-9:
                    side=1 if delta[j]>=0 else -1
                    mode[j]=side if side*rate[j]>0 else 0
            changes=[int(j) for j in np.flatnonzero(mode!=old)]
            events.append(dict(t=end,joints=changes,before=old.tolist(),after=mode.tolist(),rate=rate.tolist()))
            # Exact event state continuous. A 1e-10 s one-sided restart avoids zero-time retrigger.
            # Its full state and ledger are advanced; no resetting position or velocity.
            h=min(1e-10,duration-end)
            y=last+h*rhs(end,last,mode);t=end+h;nudges+=1
            while pos<len(times) and times[pos]<t:
                states[pos]=last+(times[pos]-end)*rhs(end,last,mode);pos+=1
        if pos!=len(times):raise RuntimeError(f"missing samples {pos}/{len(times)}")
    observations=[rhs.observe(t,y) for t,y in zip(times,states)]
    z={k:np.array([o[k] for o in observations]) for k in observations[0]}
    z.update(t=times,state=states[:,:6*n].reshape(-1,6,n),balance=z["energy_parts"].sum(axis=1)-z["energy_parts"][0].sum()-states[:,-3]+states[:,-2],abs_work=states[:,-1],energy=z["energy_parts"].sum(axis=1))
    info=dict(method=method,segmented=actual_segmented,wall_s=perf_counter()-start,nfev=rhs.evaluations,nodes=nodes,roots=roots,nudges=nudges,mode_violations=mode_violations,events=events,segments=segments,rtol=rtol,atol=atol,max_step=max_step,max_current_A=float(np.max(abs(z["current"]))),max_delivered_Nm=float(np.max(abs(z["delivered"]))))
    return z,info

def reference(c,duration=.4,sample=.001,method="Radau"):
    _,arm,p=parameters(c);rr=ReferenceRigid(arm);cfg=P["numerical"];n=c.n
    y0=np.r_[*initial(c),0.,0.,0.];times=np.linspace(0,duration,round(duration/sample)+1)
    begin=perf_counter();calls=0
    def rhs(t,y):
        nonlocal calls
        calls+=1
        if calls>400000:raise RuntimeError("reference evaluation budget exceeded")
        return independent_terms(y,c,rr,p,t)[0]
    sol=solve_ivp(rhs,(0,duration),y0,t_eval=times,method=method,rtol=cfg["reference_rtol"],atol=cfg["reference_atol"],max_step=cfg["reference_max_step_s"])
    if not sol.success:raise RuntimeError(sol.message)
    terms=[independent_terms(y,c,rr,p,t) for t,y in zip(times,sol.y.T)]
    E=np.array([v[2] for v in terms])
    return dict(t=times,state=sol.y[:6*n].T.reshape(-1,6,n),delivered=np.array([v[1] for v in terms]),energy_parts=E,balance=E.sum(axis=1)-E[0].sum()-sol.y[-3]+sol.y[-2],abs_work=sol.y[-1]),dict(method=method,wall_s=perf_counter()-begin,nfev=calls)

def compare(z,ref,info=None):
    limits=P["numerical"]["limits"]
    e=np.max(abs(z["state"]-ref["state"]),axis=(0,2))
    error=dict(q_rad=float(e[0]),v_rad_s=float(e[1]),s_rad=float(e[2]),w_rad_s=float(e[3]),i_A=float(e[4]),temperature_C=float(e[5]),transmitted_Nm=float(np.max(abs(z["delivered"]-ref["delivered"]))))
    energy=float(np.max(abs(z["balance"])));budget=limits["energy_abs_J"]+limits["energy_rel"]*float(z["abs_work"][-1])
    passed=all(error[k]<=limits[k] for k in ("q_rad","v_rad_s","s_rad","w_rad_s","i_A","transmitted_Nm")) and energy<=budget and (not info or info.get("mode_violations",0)==0)
    worst=int(np.unravel_index(np.argmax(abs(z["delivered"]-ref["delivered"])),z["delivered"].shape)[0])
    return dict(errors=error,energy_max_J=energy,energy_budget_J=budget,pass_gate=bool(passed),worst_tau_time_s=float(z["t"][worst]))

def save_trace(path,z):
    np.savez_compressed(path,**{k:v for k,v in z.items() if isinstance(v,np.ndarray)})
