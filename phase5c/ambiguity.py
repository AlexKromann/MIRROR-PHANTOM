"""Static multi-joint exact ambiguity and bounded linear-program witnesses."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
from src.p5_lab.rigid import arm_for
from src.p5c_lab.integration import verify_protocol

def worlds(n,dm):
    arm=arm_for(n);q=np.r_[-np.pi/2+.12,np.linspace(.04,-.025,n-1)]
    a=np.zeros(n);J=arm.tip_jac(q).T;b=arm.inverse(q,a,a);H=arm.payload_inverse(q,a,a)
    F0=np.array([0.,-dm*arm.g/2]);F1=-F0
    tau=b-J@F0;G=2.;k0=100.;gap0=.006;k1=80.
    s=q+np.sign(tau)*(gap0+abs(tau)/k0);gap1=gap0+abs(tau)*(1/k0-1/k1)
    i=tau/G;V=2*i
    # Sign-correct static configuration: k1*(abs(s-q)-gap1) equals original tau.
    assert min(gap1)>=0 and max(gap1)<=.015
    pred1=b+dm*H-J@F1
    mesh1=np.sign(s-q)*k1*(abs(s-q)-gap1)
    return dict(n=n,dm=dm,q=q.tolist(),rotor=s.tolist(),i=i.tolist(),V=V.tolist(),tau=tau.tolist(),
                first=dict(mass=0.,force=F0.tolist(),k=k0,gap=[gap0]*n),
                second=dict(mass=dm,force=F1.tolist(),k=k1,gap=gap1.tolist()),
                common_force_reading=[0.,0.],required_common_bias_N=(dm*arm.g/2),
                link_error_Nm=float(np.max(abs(tau-pred1))),mesh_error_Nm=float(np.max(abs(tau-mesh1))))

def interval(world,tier):
    n=world["n"];arm=arm_for(n);q=np.array(world["q"]);s=np.array(world["rotor"]);i=np.array(world["i"]);actual=np.array(world["tau"])
    b=arm.inverse(q,np.zeros(n),np.zeros(n));H=arm.payload_inverse(q,np.zeros(n),np.zeros(n));J=arm.tip_jac(q).T
    # x: mass, point-equivalent internal mass, Fx,Fy, G_j,k_j,u_j=k_j*gap_j,tau_j
    size=4+4*n;G=4;K=4+n;U=4+2*n;T=4+3*n
    bounds=[(0,.25),(0,.25) if tier=="trusted_force_internal_mass" else (0,0),(-.6,.6),(-.6,.6)]
    if tier in ("trusted_force","trusted_force_internal_mass"):
        F=world["second" if tier=="trusted_force_internal_mass" else "first"]["force"];bounds[2:4]=[(v,v) for v in F]
    if tier=="common_bias":bounds[2:4]=[(-.2,.2)]*2
    bounds.extend([(1.8,2.2)]*n+[(40,120)]*n+[(0,1.8)]*n)
    bounds.extend([(x,x) if tier!="motor_only" else (None,None) for x in actual])
    eq=[];rhs=[];ineq=[]
    for j in range(n):
        r=np.zeros(size);r[:2]=H[j];r[2:4]=-J[j];r[T+j]=-1;eq.append(r);rhs.append(-b[j])
        r=np.zeros(size);r[G+j]=i[j];r[T+j]=-1;eq.append(r);rhs.append(0.)
        # Static nonzero current, calibrated positive gain, zero static friction imply loaded side.
        r=np.zeros(size);r[K+j]=s[j]-q[j];r[U+j]=-np.sign(s[j]-q[j]);r[T+j]=-1;eq.append(r);rhs.append(0.)
        r=np.zeros(size);r[U+j]=1;r[K+j]=-.015;ineq.append(r)
    A=np.array(eq);B=np.array(rhs);C=np.array(ineq)
    values=[];witness=[]
    for sign in (1,-1):
        obj=np.zeros(size);obj[0]=sign
        res=linprog(obj,A_ub=C,b_ub=np.zeros(n),A_eq=A,b_eq=B,bounds=bounds,method="highs",
                    options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
        if not res.success:return dict(status=res.message)
        assert np.max(abs(A@res.x-B))<1e-8 and np.max(C@res.x)<1e-8
        values.append(float(res.x[0]));witness.append(res.x.tolist())
    return dict(status="optimal",interval_kg=values,diameter_kg=values[1]-values[0],witness=witness)

if __name__=="__main__":
    verify_protocol();rows=[]
    for n in (2,3,4):
        w=worlds(n,.08);small=worlds(n,.03)
        rows.append(dict(n=n,exact_pair=w,common_fault_pair=small,
            intervals={tier:interval(small,tier) for tier in ("motor_only","independent_torque","trusted_force","common_bias","trusted_force_internal_mass")}))
    Path("results/Phase-5C/ambiguity.json").write_text(json.dumps(rows,indent=2))
    for r in rows:print(r["n"],r["exact_pair"]["link_error_Nm"],r["exact_pair"]["mesh_error_Nm"],{k:v.get("interval_kg",v["status"]) for k,v in r["intervals"].items()})

