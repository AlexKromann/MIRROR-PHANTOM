"""Phase 5B virtual open-loop plant, independent reference and evidence traces.
Coordinates: reflected motor angle s, link angle q, current i and temperature T.
"""
from dataclasses import dataclass,asdict,replace
from pathlib import Path
from time import perf_counter
import hashlib,json
import numpy as np
import mujoco as mj
from scipy.integrate import solve_ivp
from src.p5_lab.rigid import arm_for,model_for
from src.p5_lab.drive import DriveParameters,mesh,friction,resistance,coupled_step

PROTOCOL=Path(__file__).resolve().parents[2]/"experiments/p5-2-protocol.json"
P=json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
def verify_protocol():
    h=hashlib.sha256(PROTOCOL.read_bytes()).hexdigest()
    assert h==PROTOCOL.with_suffix(".sha256").read_text().strip()
    return h

@dataclass(frozen=True)
class Case:
    n:int=3
    seed:int=6211
    geometry:float=1.
    payload:float=.08
    center_scale:float=1.
    inertia_scale:float=1.
    drive_scale:float=1.
    gain:float=2.
    rotor_inertia:float=.006
    stiffness:float=80.
    gap:float=.006
    mesh_damping:float=.25
    resistance:float=2.
    inductance:float=.004
    temperature:float=25.
    link_extra_damping:float=0.
    force_x:float=.10
    force_y:float=-.25
    force_mode:str="constant"
    preload:bool=False
    excitation:float=1.
    fault:str="healthy"
    noise:float=1.
    def __post_init__(self):
        if type(self.n) is not int or not 1<=self.n<=4:raise ValueError("joint count")
        if type(self.seed) is not int or not 0<=self.seed<2**32:raise ValueError("seed")
        if self.force_mode not in ("constant","variable"):raise ValueError("force mode")
        if self.fault not in ("healthy","common","independent","drop","clock","combined"):raise ValueError("fault")
        if type(self.preload) is not bool:raise ValueError("preload")
        bounds={"geometry":(.65,1.35),"payload":(0,.25),"center_scale":(.5,1.6),"inertia_scale":(.5,2),"drive_scale":(.4,2.5),"gain":(1.8,2.2),"rotor_inertia":(.004,.009),"stiffness":(40,120),"gap":(0,.015),"mesh_damping":(.1,.4),"resistance":(1.8,2.3),"inductance":(.003,.006),"temperature":(15,65),"link_extra_damping":(0,.035),"force_x":(-.6,.6),"force_y":(-.6,.6),"excitation":(.2,1.5),"noise":(0,2)}
        for k,(a,b) in bounds.items():
            v=getattr(self,k)
            if isinstance(v,bool) or not np.isfinite(v) or not a<=v<=b:raise ValueError(k)

def parameters(c):
    nominal=arm_for(c.n,c.geometry)
    actual=arm_for(c.n,c.geometry,payload=c.payload,center_scale=c.center_scale,inertia_scale=c.inertia_scale)
    actual=replace(actual,damping=tuple(np.array(actual.damping)+c.link_extra_damping))
    p=replace(DriveParameters(),gain=c.gain,inertia=c.rotor_inertia,stiffness=c.stiffness,gap=c.gap,mesh_damping=c.mesh_damping,resistance=c.resistance,inductance=c.inductance,viscous=.025*c.drive_scale,coulomb=.025*c.drive_scale)
    return nominal,actual,p

def initial(c):
    q=np.zeros(c.n);q[0]=-np.pi/2
    q[1:]=np.linspace(.08,-.08,c.n-1)
    s=q.copy()
    if c.preload:s+=np.where(np.arange(c.n)%2==0,1.,-1.)*(c.gap+.002)
    return q,np.zeros(c.n),s,np.zeros(c.n),np.zeros(c.n),np.full(c.n,c.temperature)

def voltage(t,c):
    j=np.arange(c.n);f=1.8+.37*j+.1*np.sin(c.seed+j)
    return c.excitation*(.65*np.sin(2*np.pi*f*t+.25*j)+.32*np.sin(2*np.pi*(.65+.1*j)*t+.13*c.seed)+.15*np.cos(2*np.pi*3.4*t+.3*j))

def external(t,c):
    base=np.array([c.force_x,c.force_y])
    return base if c.force_mode=="constant" else base+.09*np.array([np.sin(2*t),.8*np.cos(2.3*t)])

class ReferenceRigid:
    """Independent vectorized Cartesian-Jacobian implementation.
    Does not call MuJoCo or Phase5A Arm.terms in ODE."""
    def __init__(self,arm):
        n=arm.n
        self.arm=arm;self.n=n
        self.dist=np.tril(np.tile(arm.lengths,(n,1)),-1)+np.diag(arm.centers)
        self.selector=np.tril(np.ones((n,n)))
        self.angular=self.selector.T@np.diag(arm.inertias)@self.selector
        self.mass=np.array(arm.masses);self.damping=np.array(arm.damping)
    def terms(self,q,v):
        a=self.selector@q;w=self.selector@v
        e=np.stack((np.cos(a),np.sin(a)),axis=1)
        r=self.dist[:,:,None]*e[None,:,:]
        t=np.stack((-r[:,:,1],r[:,:,0]),axis=2)
        jac=np.cumsum(t[:,::-1,:],axis=1)[:,::-1,:].transpose(0,2,1)
        a0=-(r*w[None,:,None]**2).sum(axis=1)
        grav=a0+[0.,self.arm.g]
        M=self.angular+np.einsum("m,mki,mkj->ij",self.mass,jac,jac)
        bias=np.einsum("m,mki,mk->i",self.mass,jac,grav)+self.damping*v
        tiprot=np.array(self.arm.lengths)[:,None]*np.stack((-e[:,1],e[:,0]),axis=1)
        tip=np.cumsum(tiprot[::-1],axis=0)[::-1].T
        potential=self.arm.g*self.mass@r[:,:,1].sum(axis=1)
        return M,bias,tip,potential

def independent_terms(y,c,rr,p,t):
    q,v,s,w,i,T=y[:6*c.n].reshape(6,c.n)
    delta=s-q;rate=w-v;pen=np.maximum(np.abs(delta)-p.gap,0.)
    sign=np.sign(delta);tau=np.where(pen>0,sign*np.maximum(0.,p.stiffness*pen+p.mesh_damping*sign*rate),0.)
    dm=tau*rate-p.stiffness*pen*sign*rate
    fm=p.viscous*w+p.coulomb*np.tanh(w/.05)
    R=p.resistance*(1+p.alpha*(T-p.ambient))
    M,b,B,pot=rr.terms(q,v)
    F=external(t,c);V=voltage(t,c)
    acc=np.linalg.solve(M,tau+B.T@F-b)
    current_dot=(V-R*i-p.gain*w)/p.inductance
    wd=(p.gain*i-tau-fm)/p.inertia
    Td=(R*i*i-(T-p.ambient)/p.thermal_resistance)/p.thermal_capacity
    E_link=.5*v@M@v+pot;E_rot=.5*p.inertia*(w@w);E_el=.5*p.inductance*(i@i);E_s=.5*p.stiffness*(pen@pen)
    source=float(V@i+F@(B@v));loss=float(np.sum(R*i*i)+fm@w+rr.damping@(v*v)+dm.sum())
    return np.r_[v,acc,w,wd,current_dot,Td,source,loss,abs(source)],tau,np.array([E_link,E_rot,E_el,E_s]),source,loss

def independent(c,duration,sample=.001):
    _,actual,p=parameters(c);rr=ReferenceRigid(actual)
    y0=np.r_[*initial(c),0.,0.,0.]
    times=np.linspace(0,duration,round(duration/sample)+1)
    begin=perf_counter()
    sol=solve_ivp(lambda t,y:independent_terms(y,c,rr,p,t)[0],(0,duration),y0,t_eval=times,method="DOP853",rtol=1e-10,atol=1e-12,max_step=.00015)
    if not sol.success or sol.y.shape[1]!=len(times):raise RuntimeError(sol.message)
    tau=[];E=[]
    for t,y in zip(times,sol.y.T):
        _,tq,ener,_,_=independent_terms(y,c,rr,p,t);tau.append(tq);E.append(ener)
    E=np.array(E);balance=E.sum(axis=1)-E[0].sum()-sol.y[-3]+sol.y[-2]
    return {"t":times,"state":sol.y[:6*c.n].T.reshape(-1,6,c.n),"delivered":np.array(tau),"energy_parts":E,"balance":balance,"abs_work":sol.y[-1],"wall_s":perf_counter()-begin,"nfev":sol.nfev}

def primary(c,duration,dt=.000125,sample=.005):
    nominal,arm,p=parameters(c);model=model_for(arm,dt);d=mj.MjData(model)
    q,v,s,w,i,T=initial(c);d.qpos[:]=q;d.qvel[:]=v
    steps=round(duration/dt);stride=round(sample/dt)
    if abs(dt*stride-sample)>1e-10:raise ValueError("sample grid")
    rec={k:[] for k in ("t","q","v","a","rotor","rotor_velocity","current","temperature","voltage","delivered","proxy","external","force","energy_parts","balance","abs_work","reference","command")}
    source_sum=loss_sum=abs_work=0.;initial_E=None;max_i=0.;max_tau=0.;begin=perf_counter()
    for k in range(steps+1):
        t=k*dt;q=d.qpos.copy();v=d.qvel.copy();F=external(t,c);V=voltage(t,c)
        tau,U,_=mesh(s-q,w-v,p);ext=arm.tip_jac(q).T@F
        d.ctrl[:]=tau;d.qfrc_applied[:]=ext;mj.mj_forward(model,d)
        a=d.qacc.copy()
        max_i=max(max_i,float(np.max(abs(i))));max_tau=max(max_tau,float(np.max(abs(tau))))
        if k%stride==0:
            mj.mj_energyPos(model,d);mj.mj_energyVel(model,d)
            E=np.array([d.energy.sum(),.5*p.inertia*(w@w),.5*p.inductance*(i@i),U.sum()])
            if initial_E is None:initial_E=float(E.sum())
            values=(t,q,v,a,s,w,i,T,V,tau,p.gain*i,ext,F,E,E.sum()-initial_E-source_sum+loss_sum,abs_work,initial(c)[0],p.gain*i)
            for name,val in zip(rec,values,strict=True):rec[name].append(np.array(val).copy())
        if k==steps:break
        s,w,i,T,source,loss,_=coupled_step(model,d,s,w,i,T,voltage(t+.5*dt,c),t,dt,p,lambda x:external(x,c),arm.tip_jac,0.)
        source_sum+=dt*source;loss_sum+=dt*loss;abs_work+=dt*abs(source)
        if not np.isfinite(np.r_[d.qpos,d.qvel,s,w,i,T]).all():raise RuntimeError("nonfinite")
    z={k:np.array(v) for k,v in rec.items()}
    z["state"]=np.stack([z[k] for k in ("q","v","rotor","rotor_velocity","current","temperature")],axis=1)
    z["energy"]=z["energy_parts"].sum(axis=1)
    z["wall_s"]=perf_counter()-begin;z["max_current_A"]=max_i;z["max_delivered_Nm"]=max_tau
    return nominal,arm,p,z
