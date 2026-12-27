"""Fresh timed external-load plant using immutable Phase 5C mesh and independent equations."""
from time import perf_counter
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor
import json,os
import numpy as np
import mujoco as mj
from scipy.integrate import solve_ivp
from src.p5e_lab.protocol import P as OLD
from src.p5f_lab.protocol import P,OUT,verify
from src.p5b_lab.model import Case,parameters,initial,voltage,ReferenceRigid
from src.p5_lab.rigid import model_for
from src.p5_lab.drive import mesh,friction,resistance
from src.p5c_lab.integration import compare,save_trace

N=P['numerical']
def load_profile(t,condition):
    # A finite cosine rise is deliberately used to avoid an artificial impulse.
    if condition not in ('persistent','weak','ramp','pulse','combined','common_combined'):return np.zeros(2)
    F=np.array([.14,-.29]) if condition!='weak' else np.array([.045,-.09])
    rise=N['ramp_rise_s'] if condition=='ramp' else N['rise_s'];x=np.clip((t-N['onset_s'])/rise,0.,1.)
    envelope=.5-.5*np.cos(np.pi*x)
    if condition=='pulse':
        x=np.clip((t-N['pulse_end_s'])/rise,0.,1.);envelope*=.5+.5*np.cos(np.pi*x)
    return F*envelope

def solve(case,condition,independent=False):
    nominal,arm,p=parameters(case);n=case.n;rigid=ReferenceRigid(arm) if independent else None
    if not independent:m=model_for(arm,.00025);d=mj.MjData(m)
    calls=0
    def terms(t,y,observation=False):
        nonlocal calls
        calls+=1
        if calls>600000:raise RuntimeError('finite numerical budget exceeded')
        q,v,s,w,i,T=y[:6*n].reshape(6,n);delta=s-q;rate=w-v;F=load_profile(t,condition);V=voltage(t,case)
        if independent:
            pen=np.maximum(abs(delta)-p.gap,0.);sgn=np.sign(delta)
            tau=np.where(pen>0,sgn*np.maximum(0,p.stiffness*pen+p.mesh_damping*sgn*rate),0.);U=.5*p.stiffness*pen**2
            loss=tau*rate-p.stiffness*pen*sgn*rate
            R=p.resistance*(1+p.alpha*(T-p.ambient));drag=p.viscous*w+p.coulomb*np.tanh(w/.05)
            M,b,J,pot=rigid.terms(q,v);ext=J.T@F;a=np.linalg.solve(M,tau+ext-b)
            E_link=.5*v@M@v+pot
        else:
            tau,U,loss=mesh(delta,rate,p);R=resistance(T,p);drag=friction(w,p)
            J=arm.tip_jac(q);ext=J.T@F;d.qpos[:]=q;d.qvel[:]=v;d.ctrl[:]=tau;d.qfrc_applied[:]=ext;mj.mj_forward(m,d)
            a=d.qacc.copy();mj.mj_energyPos(m,d);mj.mj_energyVel(m,d);E_link=float(d.energy.sum())
        aw=(p.gain*i-tau-drag)/p.inertia;idot=(V-R*i-p.gain*w)/p.inductance
        temp=(R*i*i-(T-p.ambient)/p.thermal_resistance)/p.thermal_capacity
        E=np.array([E_link,.5*p.inertia*(w@w),.5*p.inductance*(i@i),U.sum()])
        power=float(V@i+F@(J@v));lost=float(np.sum(R*i*i)+drag@w+np.asarray(arm.damping)@(v*v)+loss.sum())
        if observation:return dict(q=q.copy(),v=v.copy(),a=a,rotor=s.copy(),rotor_velocity=w.copy(),current=i.copy(),temperature=T.copy(),voltage=V,delivered=tau,proxy=p.gain*i,external=ext,force=F,energy_parts=E)
        return np.r_[v,a,w,aw,idot,temp,power,lost,abs(power)]
    y0=np.r_[*initial(case),0.,0.,0.];times=np.linspace(0,N['duration_s'],round(N['duration_s']/N['sample_s'])+1)
    start=perf_counter();sol=solve_ivp(terms,(0,N['duration_s']),y0,method='DOP853' if independent else 'RK45',t_eval=times,rtol=1e-10 if independent else 1e-9,atol=1e-12 if independent else 1e-11,max_step=.00015 if independent else .0005)
    if not sol.success or len(sol.t)!=len(times):raise RuntimeError(sol.message)
    rows=[terms(t,y,True) for t,y in zip(times,sol.y.T)];z={k:np.array([r[k] for r in rows]) for k in rows[0]}
    z.update(t=times,state=sol.y[:6*n].T.reshape(-1,6,n),balance=z['energy_parts'].sum(axis=1)-z['energy_parts'][0].sum()-sol.y[-3]+sol.y[-2],abs_work=sol.y[-1],energy=z['energy_parts'].sum(axis=1))
    return z,dict(method='DOP853 Cartesian' if independent else 'RK45 MuJoCo',wall_s=perf_counter()-start,nfev=calls,mode_violations=0)

def case_for(seed,n,condition):
    kw=dict(n=n,seed=seed,geometry=.91 if n==2 else 1.09,payload=.08 if condition in ('payload','combined','common_combined') else 0.,force_x=0.,force_y=0.,preload=n==3)
    if condition=='drive_shift':kw.update(gain=1.84,rotor_inertia=.008,drive_scale=1.5,stiffness=65.)
    if condition in ('common_fault','common_combined'):kw.update(fault='common')
    return Case(**kw)
def work(item):
    seed,n,condition,dev=item;case=case_for(seed,n,condition);tag=f'{seed}-{condition}';d=OUT/'plant'/tag;d.mkdir(parents=True,exist_ok=True)
    try:
        z,info=solve(case,condition);r,ri=solve(case,condition,True);gate=compare(z,r,info)
        save_trace(d/'plant.npz',z);save_trace(d/'independent.npz',r)
        out=dict(tag=tag,condition=condition,dev=dev,case=asdict(case),verification=gate,primary=info,reference=ri)
    except Exception as e:out=dict(tag=tag,condition=condition,dev=dev,case=asdict(case),verification=dict(pass_gate=False,error=str(e)))
    (d/'summary.json').write_text(json.dumps(out,indent=2));return out
def main():
    verify()
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    tasks=[(6601,2,c,True) for c in N['development_cases']]+[(s,n,c,False) for s,n in zip(N['heldout_seeds'],N['heldout_counts']) for c in N['heldout_cases']]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for r in pool.map(work,tasks):
            rows.append(r);print(r['tag'],r['verification']['pass_gate'],r['verification'].get('error',''),flush=True)
    (OUT/'plant-bank.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
