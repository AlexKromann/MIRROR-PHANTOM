"""Conditional set-membership and conventional torque baselines.
LP is an outer relaxation under declared bounded model/regressor assumptions.
No hidden contact state, future samples, or plant data.
"""
import numpy as np
from scipy.optimize import linprog
from src.p5b_lab.model import P

I=P["id"]; S=P["sensor"]

def torque_envelope(block,bd,exact=False):
    # Conservative union over gap, positive/negative engagement and unilateral retreat.
    delta=block["delta_samples"];rate=block["rate_samples"]
    de=0. if exact else 2*S["angle_error_rad"]+.0004
    re=0. if exact else 2*S["derivative_allowance_rad_s"]
    kmin,kmax=bd["stiffness"];bmin,bmax=bd["gap"];cmin,cmax=bd["mesh_damping"]
    upper=np.maximum(0,kmax*np.maximum(delta+de-bmin,0)+cmax*np.maximum(rate+re,0))
    lower=-np.maximum(0,kmax*np.maximum(-delta+de-bmin,0)+cmax*np.maximum(-rate+re,0))
    # A side impossible if even largest displacement cannot engage.
    upper=np.where(delta+de>bmin,upper,0.)
    lower=np.where(-delta+de>bmin,lower,0.)
    positive_min=kmin*(delta-de-bmax)+np.minimum(cmin*(rate-re),cmax*(rate-re))
    negative_min=kmin*(-delta-de-bmax)+np.minimum(cmin*(-rate-re),cmax*(-rate-re))
    robust_pos=(delta-de>bmax)&(positive_min>0)
    robust_neg=(-delta-de>bmax)&(negative_min>0)
    lower=np.where(robust_pos,positive_min,lower)
    upper=np.where(robust_neg,-negative_min,upper)
    sign=np.where(np.all(robust_pos,axis=0),1,np.where(np.all(robust_neg,axis=0),-1,0))
    # Mean bounds using min/max rather than naïve sample mean: encloses weighted quadrature.
    return lower.min(axis=0),upper.max(axis=0),sign

def construct(blocks,n,tier="coupled",radius_scale=1.,exact=False):
    if not blocks:return None
    calibrated=tier in ("calibrated","trusted","torque","quiet")
    bd=P["calibrated_bounds"] if calibrated else P["bounds"]
    names=["m","G","Jr","b","fc","d","R","L","k","u","c","bt","bv","bf_x","bf_y"]
    if exact and tier=="oracle_fixed":
        bd=dict(P["calibrated_bounds"],gain=[2,2],inertia=[.006,.006],viscous=[.025,.025],coulomb=[.025,.025],link_extra_damping=[0,0],resistance=[2,2],inductance=[.004,.004],stiffness=[80,80],gap=[.006,.006],mesh_damping=[.25,.25],common_torque_bias_Nm=0.,common_electrical_bias_V=0.,common_force_bias_N=0.)
    use_elec=tier!="motor"
    use_spring=tier not in ("motor","electrical")
    use_ref=tier in ("trusted","ref_trusted_broad","faultaware","torque","faultaware_torque")
    use_torque=tier in ("torque","torque_only","faultaware_torque")
    bias_force=bd["common_force_bias_N"] if tier in ("faultaware","faultaware_torque") else 0.
    bounds=[tuple(I["mass_kg"]),tuple(bd["gain"]),tuple(bd["inertia"]),tuple(bd["viscous"]),tuple(bd["coulomb"]),tuple(bd["link_extra_damping"]),tuple(bd["resistance"]),tuple(bd["inductance"]),tuple(bd["stiffness"]),(0.,bd["stiffness"][1]*bd["gap"][1]),tuple(bd["mesh_damping"]),(-bd["common_torque_bias_Nm"],bd["common_torque_bias_Nm"]),(-bd["common_electrical_bias_V"],bd["common_electrical_bias_V"]),(-bias_force,bias_force),(-bias_force,bias_force)]
    for bidx,b in enumerate(blocks):
        lower,upper,sign=torque_envelope(b,bd,exact)
        for j in range(n):
            names.append(f"tau{bidx}_{j}")
            bounds.append((float(lower[j]),float(upper[j])) if use_spring else (-6.,6.))
        for k in range(2):
            names.append(f"F{bidx}_{k}")
            bounds.append((0.,0.) if tier=="quiet" else (-I["force_component_N"],I["force_component_N"]))
    N=len(names);index={k:j for j,k in enumerate(names)};A=[];y=[];kind=[]
    def row(coeff):
        r=np.zeros(N)
        for k,v in coeff.items():r[index[k]]=v
        return r
    def inequality(coeff,maximum,label):
        A.append(row(coeff));y.append(maximum);kind.append(label)
    def slab(coeff,center,radius,label):
        r=row(coeff);A.extend((r,-r));y.extend((center+radius,-center+radius));kind.extend((label,label))
    inequality({"k":bd["gap"][0],"u":-1},0,"gap_prior")
    inequality({"k":-bd["gap"][1],"u":1},0,"gap_prior")
    for bidx,b in enumerate(blocks):
        span=b["t"]-b["start"];_,_,sign=torque_envelope(b,bd,exact)
        for j in range(n):
            tau=f"tau{bidx}_{j}"
            # Conservative explicit propagated allowances. Derivative budget is an
            # empirical design allowance, not an independently certified bounded error.
            if exact:mr=lr=er=1e-8;sr=1e-8
            else:
                dre=S["derivative_allowance_rad_s"]
                mr=radius_scale*(I["motor_radius_Nm"]+bd["gain"][1]*S["current_error_A"]+bd["inertia"][1]*2*dre/span+bd["viscous"][1]*dre+bd["coulomb"][1]*min(2,dre/.05))
                lr=radius_scale*(I["link_radius_Nm"]+float(b["force_variation_radius"][j]))
                er=radius_scale*(I["electrical_radius_V"]+bd["resistance"][1]*S["current_error_A"]+bd["gain"][1]*dre)
                sr=radius_scale*(bd["stiffness"][1]*(2*S["angle_error_rad"]+.0004)+bd["mesh_damping"][1]*2*dre)
            slab({tau:1,"G":-b["i"][j],"Jr":b["dw"][j],"b":b["w"][j],"fc":b["fr"][j],"bt":1},0,mr,"motor")
            slab({tau:1,"m":-b["H"][j],"d":-b["v"][j],f"F{bidx}_0":b["B"][j,0],f"F{bidx}_1":b["B"][j,1]},b["b"][j],lr,"link")
            if use_elec:
                slab({"R":b["Rfeature"][j],"L":b["di"][j],"G":b["w"][j],"bv":1},b["V"][j],er,"electrical")
            if use_spring and sign[j]!=0:
                slab({tau:1,"k":-b["delta"][j],"u":float(sign[j]),"c":-b["rate"][j]},0,sr,"known-engagement")
            if use_torque and b["torque"] is not None:
                slab({tau:1},b["torque"][j],1e-8 if exact else radius_scale*S["torque_error_Nm"],"independent_torque")
        if use_ref:
            # Do not pretend that disagreement means known true reference.
            # Trusted tier admits only consistent pair; fault-aware includes both
            # with a shared bias variable, retains disagreement as infeasibility.
            if b["reference_agrees"] or tier in ("faultaware","faultaware_torque"):
                for ref in ("force","witness"):
                    if b[ref] is None:continue
                    for k,bname in enumerate(("bf_x","bf_y")):
                        slab({f"F{bidx}_{k}":1,bname:1},b[ref][k],1e-8 if exact else radius_scale*S["force_error_N"],"force_reference")
        if bidx>0:
            dtime=b["t"]-blocks[bidx-1]["t"]
            for j in range(2):
                slab({f"F{bidx}_{j}":1,f"F{bidx-1}_{j}":-1},0,I["force_slew_N_s"]*dtime+1e-8,"force_slew")
    return dict(A=np.array(A),y=np.array(y),bounds=bounds,names=names,kinds=kind,index=index)

def endpoint(problem,target,sign=1.,solver="highs"):
    A=problem["A"];y=problem["y"];bounds=problem["bounds"];N=len(bounds)
    c=np.zeros(N)
    for name,value in target.items():c[problem["index"][name]]=sign*value
    # Explicit scales from bounds, including fixed variables; check physical primal residual independently.
    scale=np.array([max(abs(lo),abs(hi),1e-3) for lo,hi in bounds])
    result=linprog(c*scale,A_ub=A*scale,b_ub=y,bounds=[(lo/s,hi/s) for (lo,hi),s in zip(bounds,scale)],method=solver,options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9,"ipm_optimality_tolerance":1e-10})
    if not result.success:return dict(status=int(result.status),message=str(result.message),value=None)
    x=result.x*scale
    violation=max(0.,float(np.max(A@x-y)),max((lo-v for v,(lo,hi) in zip(x,bounds))),max((v-hi for v,(lo,hi) in zip(x,bounds))))
    value=float(c@x/sign)
    if violation>1e-7:return dict(status=5,message="primal residual exceeds tolerance",value=None,primal_violation=violation)
    # Independent objective certificate from dual multipliers in scaled variables.
    dual=float(result.ineqlin.marginals@y)
    scaled_bounds=np.array([(lo/s,hi/s) for (lo,hi),s in zip(bounds,scale)])
    dual+=float(result.lower.marginals@scaled_bounds[:,0]+result.upper.marginals@scaled_bounds[:,1])
    return dict(status=0,value=value,x=x.tolist(),primal_violation=violation,duality_gap=float(abs(result.fun-dual)))

def extrema(problem,target,verify_solver=False):
    if problem is None:return dict(status="unavailable",interval=None)
    low=endpoint(problem,target,1);high=endpoint(problem,target,-1)
    if low["status"] or high["status"]:
        return dict(status="infeasible" if low["status"]==2 or high["status"]==2 else "solver_failure",interval=None,low=low,high=high)
    result=dict(status="feasible",interval=[low["value"],high["value"]],diameter=high["value"]-low["value"],low=low,high=high)
    if verify_solver:
        a=endpoint(problem,target,1,"highs-ipm");b=endpoint(problem,target,-1,"highs-ipm")
        result["independent_solver"]={"low":a.get("value"),"high":b.get("value"),"agree":a["status"]==b["status"]==0 and abs(a["value"]-low["value"])<1e-7 and abs(b["value"]-high["value"])<1e-7}
    return result

def compact_region(result):
    return {k:v for k,v in result.items() if k not in ("low","high")}

def fit_baselines(blocks,n):
    train=[b for b in blocks if b["t"]<=I["train_end_s"]];test=[b for b in blocks if b["t"]>I["train_end_s"]]
    if len(train)<3 or len(test)<2:return {}
    out={}
    for method in ("proxy","motor_balance","spring_nominal"):
        def matrix(rows):
            X=np.vstack([np.column_stack((b["H"],-b["B"],b["v"])) for b in rows])
            y=np.concatenate([b[method]-b["b"] for b in rows])
            return X,y
        X,y=matrix(train);Z,z=matrix(test);scale=np.maximum(np.sqrt(np.mean(X*X,axis=0)),1e-5);X=X/scale;Z=Z/scale
        ls=np.linalg.lstsq(X,y,rcond=1e-8)[0]
        ridge=np.linalg.solve(X.T@X+.001*len(y)*np.eye(X.shape[1]),X.T@y)
        out[method]={"rank":int(np.linalg.matrix_rank(X)),"ls_params":(ls/scale).tolist(),"ridge_params":(ridge/scale).tolist(),"fixed_nominal_test_RMSE":float(np.sqrt(np.mean(z*z))),"bias_test_RMSE":float(np.sqrt(np.mean((z.reshape(-1,n)-y.reshape(-1,n).mean(axis=0))**2))),"ls_test_RMSE":float(np.sqrt(np.mean((z-Z@ls)**2))),"ridge_test_RMSE":float(np.sqrt(np.mean((z-Z@ridge)**2)))}
    return out


