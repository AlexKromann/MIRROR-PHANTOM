"""Virtual DC drive. Parameters are assumptions, not a fit to a real motor.

s=theta_motor/N; J and friction are reflected to s. Electromechanical gain
N*Kt=N*Ke preserves power. Unilateral deadzone has nonnegative dissipation.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class DriveParameters:
    gain: float = 2.0
    resistance: float = 2.0
    inductance: float = .004
    inertia: float = .006
    stiffness: float = 80.
    mesh_damping: float = .25
    gap: float = .006
    viscous: float = .025
    coulomb: float = .025
    voltage_limit: float = 12.
    current_limit: float = 1.75
    ambient: float = 25.
    thermal_capacity: float = 12.
    thermal_resistance: float = 12.
    alpha: float = .0039

def mesh(delta,rate,p):
    penetration=np.maximum(abs(delta)-p.gap,0.)
    sign=np.sign(delta)
    force=np.where(penetration>0,sign*np.maximum(0.,p.stiffness*penetration+p.mesh_damping*sign*rate),0.)
    energy=.5*p.stiffness*penetration**2
    loss=force*rate-p.stiffness*penetration*sign*rate
    return force,energy,loss

def friction(w,p):
    return p.viscous*w+p.coulomb*np.tanh(w/.05)

def resistance(temp,p):return p.resistance*(1+p.alpha*(temp-p.ambient))

def current_step(i,w,temp,voltage,dt,p):
    R=resistance(temp,p)
    a=np.exp(-R*dt/p.inductance)
    equilibrium=(voltage-p.gain*w)/R
    return a*i+(1-a)*equilibrium

def command_voltage(i,w,temp,target,dt,p):
    # Restrict voltage, independently restrict predicted next current.
    # If speed/back EMF leaves no feasible voltage, flag rather than clip state.
    R=resistance(temp,p)
    a=np.exp(-R*dt/p.inductance)
    slope=(1-a)/R
    offset=a*i-slope*p.gain*w
    lo=np.maximum(-p.voltage_limit,(-p.current_limit-offset)/slope)
    hi=np.minimum(p.voltage_limit,(p.current_limit-offset)/slope)
    request=p.resistance*target+p.gain*w+1.5*(target-i)
    feasible=lo<=hi
    voltage=np.where(feasible,np.minimum(np.maximum(request,lo),hi),np.clip(request,-p.voltage_limit,p.voltage_limit))
    return voltage,~feasible,np.abs(request-voltage)>1e-12

def thermal_step(temp,i,dt,p):
    R=resistance(temp,p)
    return temp+dt*(R*i*i-(temp-p.ambient)/p.thermal_resistance)/p.thermal_capacity
def coupled_step(model,data,s,w,i,T,voltage,time,dt,p,force_fn,jac_fn,link_friction):
    """Explicit midpoint synchronized link/rotor integration.
    MuJoCo evaluates link acceleration at start and midpoint.
    No state clipping; energy computed by midpoint power.
    """
    import mujoco as mj
    q=data.qpos.copy();v=data.qvel.copy()
    tau,_,_=mesh(s-q,w-v,p)
    aw=(p.gain*i-tau-friction(w,p))/p.inertia
    qh=q+.5*dt*v;vh=v+.5*dt*data.qacc.copy()
    sh=s+.5*dt*w;wh=w+.5*dt*aw
    ih=current_step(i,w,T,voltage,.5*dt,p)
    Th=thermal_step(T,(i+ih)/2,.5*dt,p)
    tm,_,D=mesh(sh-qh,wh-vh,p)
    ext=jac_fn(qh).T@force_fn(time+.5*dt)
    drag=link_friction*np.tanh(vh/.05)
    data.qpos[:]=qh;data.qvel[:]=vh;data.ctrl[:]=tm;data.qfrc_applied[:]=ext-drag
    mj.mj_forward(model,data)
    # Save midpoint acceleration before writing final state.
    am=data.qacc.copy()
    i1=current_step(i,wh,Th,voltage,dt,p)
    w1=w+dt*(p.gain*ih-tm-friction(wh,p))/p.inertia
    s1=s+dt*wh;T1=thermal_step(T,ih,dt,p)
    data.qpos[:]=q+dt*vh;data.qvel[:]=v+dt*am;data.time=time+dt
    power=float(voltage@ih);source=power+float(ext@vh)
    losses=float(np.sum(resistance(Th,p)*ih*ih)+friction(wh,p)@wh+drag@vh+model.dof_damping@(vh*vh)+D.sum())
    return s1,w1,i1,T1,source,losses,power
