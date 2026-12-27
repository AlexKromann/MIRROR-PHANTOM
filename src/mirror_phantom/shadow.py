"""MIRROR research-only completed-prefix identification.
Reduced point-payload/damping/force model migrated from Phase5F/G, with exact dual support.
There is no update/apply function. Conditional numerical fit is not physical set validation.
"""
from fractions import Fraction
from math import nextafter,inf,isfinite
import numpy as np
from scipy.optimize import linprog,lsq_linear

HOLD="HOLD"
TIERS=("torque_only","trusted_reference","faultaware_reference")

def lower_float(x):
    f=float(x)
    if not isfinite(f):raise ValueError("support overflow")
    return nextafter(f,-inf) if Fraction.from_float(f)>x else f

def dual_lower(A,b,bounds,obj,multipliers):
    """Exact lower support for stored binary64 LP. Valid for any nonnegative dual multipliers."""
    A=np.asarray(A,float);b=np.asarray(b,float);c=np.asarray(obj,float);lam=np.asarray(multipliers,float)
    if A.shape!=(len(b),len(c)) or len(bounds)!=len(c) or lam.shape!=b.shape or not all(np.isfinite(v).all() for v in (A,b,c,lam)):
        raise ValueError("invalid LP coefficients")
    if any(not isfinite(lo) or not isfinite(hi) or lo>hi for lo,hi in bounds) or np.any(lam<0):raise ValueError("invalid LP bounds/multiplier")
    F=lambda x:Fraction.from_float(float(x));nz=np.flatnonzero(lam);L=-sum((F(lam[i])*F(b[i]) for i in nz),Fraction())
    for j,(lo,hi) in enumerate(bounds):
        d=F(c[j])+sum((F(A[i,j])*F(lam[i]) for i in nz),Fraction());L+=min(d*F(lo),d*F(hi))
    return lower_float(L)

def support(A,b,bounds,obj):
    """Dual bound and independent center/radius LP agreement; tolerance-qualified primal witness."""
    A=np.asarray(A,float);b=np.asarray(b,float);obj=np.asarray(obj,float)
    r=linprog(obj,A_ub=A,b_ub=b,bounds=bounds,method="highs",options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9,"time_limit":2.0})
    if not r.success:return dict(status="inconsistent" if r.status==2 else "solver_failure")
    lo,hi=np.array(bounds).T;center=(lo+hi)/2;radius=(hi-lo)/2
    independent=linprog(obj*radius,A_ub=A*radius,b_ub=b-A@center,bounds=[(-1,1)]*len(obj),method="highs-ipm",
                        options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9,"ipm_optimality_tolerance":1e-10,"time_limit":2.0})
    if not independent.success:return dict(status="unqualified")
    lower=dual_lower(A,b,bounds,obj,np.maximum(0.,-r.ineqlin.marginals));upper=float(obj@r.x);other=float(obj@(center+radius*independent.x))
    violation=max(float(np.max(A@r.x-b)),float(np.max(lo-r.x)),float(np.max(r.x-hi)),0.)
    if not (violation<=1e-7 and -1e-10<=upper-lower<=1e-7 and abs(upper-other)<=1e-7):
        return dict(status="unqualified",violation=violation,dual_gap=upper-lower,independent_difference=upper-other)
    return dict(status="qualified_conditional",lower=lower,primal=upper,dual_gap=upper-lower,violation=violation,independent_difference=upper-other)

def problem(blocks,n,tier):
    K=len(blocks);size=2+2*K+2;bias=2+2*K;A=[];y=[];bounds=[(0.,.25),(0.,.035)]+[(-.6,.6)]*2*K+[(-.2,.2)]*2
    if tier!="faultaware_reference":bounds[-2:]=[(0.,0.)]*2
    def row():return np.zeros(size)
    def slab(a,b,e):A.extend((a,-a));y.extend((b+e,-b+e))
    for k,b in enumerate(blocks):
        if b["torque"] is None:return None
        ref=tier!="torque_only"
        if ref and (b["force"] is None or b["witness"] is None):return None
        for j in range(n):
            a=row();a[0]=b["H"][j];a[1]=b["v"][j]
            if ref:
                a[bias:]=b["B"][j];target=b["torque"][j]-b["b"][j]+b["product"][j]
                # Historical reduced block model explicitly assumes synchronous reference product and constant shared bias.
                error=.025+.003+b["radius"][j]
            else:
                a[2+2*k:4+2*k]=-b["B"][j];target=b["torque"][j]-b["b"][j];error=.025+.003+float(b["force_variation_radius"][j])*15/.8
            slab(a,target,error)
        if ref:
            for force in (b["force"],b["witness"]):
                for j in range(2):
                    a=row();a[2+2*k+j]=1;a[bias+j]=1;slab(a,float(force[j]),.004)
    return np.array(A),np.array(y),bounds

def region(blocks,n,tier,full=True):
    p=problem(blocks,n,tier)
    if p is None:return dict(status="unavailable")
    A,b,bounds=p;obj=np.zeros(len(bounds));obj[0]=1.
    lo=support(A,b,bounds,obj);neg=support(A,b,bounds,-obj)
    if lo["status"]!="qualified_conditional" or neg["status"]!="qualified_conditional":
        return dict(status="inconsistent" if "inconsistent" in (lo["status"],neg["status"]) else "unqualified",lower=lo,upper=neg)
    lower=max(0.,lo["lower"]);upper=min(.25,-neg["lower"])
    if lower>upper:return dict(status="unqualified")
    # Outward width and scalar necessary mass bounds. No physical containment claim.
    width=nextafter(upper-lower,inf)
    result=dict(status="qualified_conditional",interval_kg=[lower,upper],width_kg=width,mechanical_required=lower>.025,lower=lo,upper=neg)
    if full:
        K=len(blocks);axes=[]
        for j in range(2):
            v=np.zeros(len(bounds));v[2+j:2+2*K:2]=1/K
            a=support(A,b,bounds,v);d=support(A,b,bounds,-v)
            axes.append(dict(status="qualified_conditional",interval_N=[a["lower"],-d["lower"]]) if a["status"]==d["status"]=="qualified_conditional" else dict(status="unqualified"))
        extra=[]
        for j in range(2,2+2*K):
            for sign in (-1.,1.):
                row=np.zeros(len(bounds)+1);row[j]=sign;row[-1]=-1.;extra.append(row)
        extended=np.vstack((np.column_stack((A,np.zeros(len(A)))),extra));rhs=np.r_[b,np.zeros(len(extra))];objective=np.zeros(len(bounds)+1);objective[-1]=1.
        minimum=support(extended,rhs,bounds+[(0.,.6)],objective)
        result.update(mean_force_axes=axes,force_necessity=minimum,external_required=minimum["status"]=="qualified_conditional" and minimum["lower"]>.05)
    return result

def matrix(blocks):
    if not blocks or any(b["torque"] is None for b in blocks):return None
    X=np.vstack([np.column_stack((b["H"],b["v"],-b["B"])) for b in blocks])
    y=np.concatenate([b["torque"]-b["b"] for b in blocks])
    return X,y

def propose(blocks,n):
    """Issue from completed prefix only, independent of availability of future test blocks."""
    if len(blocks)<3:return dict(status="insufficient",reason="completed_blocks",validation="pending",adaptation=HOLD)
    if len(blocks)>8:return dict(status="unavailable",reason="prefix_capacity",validation="pending",adaptation=HOLD)
    data=matrix(blocks)
    if data is None:return dict(status="unavailable",reason="independent_torque_missing",validation="pending",adaptation=HOLD)
    try:
        X,y=data;scale=np.maximum(np.sqrt(np.mean(X*X,axis=0)),1e-6)
        fit=lsq_linear(X/scale,y,bounds=(np.array([0.,0.,-.6,-.6])*scale,np.array([.25,.035,.6,.6])*scale),tol=1e-10)
        if not fit.success or not np.isfinite(fit.x).all():return dict(status="unavailable",reason="fit",validation="pending",adaptation=HOLD)
        theta=fit.x/scale;v=float(theta[0]);regions={k:region(blocks,n,k) for k in TIERS};directions={}
        for k,r in regions.items():
            lower=r.get("interval_kg",[0.])[0]
            directions[k]=dict(nonincrease_kg=min(v,max(0.,2*lower)),no_overshoot_kg=min(v,max(0.,lower)))
        r=regions["faultaware_reference"];eligible=(r["status"]=="qualified_conditional" and r["width_kg"]<=.05 and r["mechanical_required"]
            and all(a["status"]=="qualified_conditional" for a in r["mean_force_axes"]) and r["force_necessity"]["status"]=="qualified_conditional")
        # Retain candidate only as a conditional research value. Eligibility is not deployment permission.
        q=directions["faultaware_reference"]["no_overshoot_kg"] if eligible else 0.
        return dict(status="issued_shadow",validation="pending",adaptation=HOLD,prefix_blocks=len(blocks),prefix_end_ns=blocks[-1]["end_ns"],
                    condition="historical reduced synchronous-product constant-common-bias model; independently verify set containment before physical interpretation",
                    fit_coefficients=theta.tolist(),regions=regions,directions=directions,conditional_candidate_kg=q,eligibility=bool(eligible))
    except (ValueError,OverflowError,np.linalg.LinAlgError,FloatingPointError):
        return dict(status="unavailable",reason="numerical_or_solver_failure",validation="pending",adaptation=HOLD)

def validate(proposal,completed_blocks,total,prefix,n):
    if proposal["status"]!="issued_shadow":return dict(status="unavailable",reason="no_issued_proposal",adaptation=HOLD)
    if not completed_blocks:return dict(status="pending",adaptation=HOLD)
    data=matrix(completed_blocks)
    if data is None:return dict(status="unavailable",reason="validation_torque_missing",adaptation=HOLD)
    try:
        X,y=data;theta=np.array(proposal["fit_coefficients"]);theta[0]=0.
        baseline=float(np.sqrt(np.mean((X@theta-y)**2)));q=float(proposal["conditional_candidate_kg"]);theta[0]=q
        error=float(np.sqrt(np.mean((X@theta-y)**2)))
        if not all(isfinite(x) for x in (error,baseline)):raise ValueError("nonfinite validation")
        later=region(list(prefix)+completed_blocks,n,"faultaware_reference",full=False)
        status="no_positive_candidate" if q==0 else "reject_prediction" if error>baseline+1e-10 else "reject_region" if later["status"]!="qualified_conditional" else "review_only"
        return dict(status=status,nominal_rmse_Nm=baseline,shadow_rmse_Nm=error,validation_blocks=len(completed_blocks),
                    completed_validation_blocks=total,later_region_status=later["status"],adaptation=HOLD)
    except (ValueError,OverflowError,FloatingPointError):
        return dict(status="unavailable",reason="validation_numerical_failure",adaptation=HOLD)
