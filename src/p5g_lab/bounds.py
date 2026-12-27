"""Conditional mathematical candidates; every decision protects only declared assumptions."""
from fractions import Fraction
from time import perf_counter
import numpy as np
from scipy.optimize import linprog

def suppression_samples(amplitude,h,a):
    """First sample k with |D-b_k|<=h, issue before updating baseline."""
    if amplitude<=h:return 0
    if a==0 or h==0 and a<1:return None
    if a==1:return 1
    if not 0<a<1 or h<0:raise ValueError('invalid EWMA')
    raw=np.log(h/amplitude)/np.log1p(-a)
    return int(np.ceil(raw-1e-12))

def max_rate(amplitude,budget,steps):
    if amplitude<=0 or budget<0 or steps<1:raise ValueError('invalid rate geometry')
    return 1. if budget>=amplitude else float(-np.expm1(np.log1p(-budget/amplitude)/steps))

def rolling_suppression(H,alpha):
    j=int(np.ceil((H+1)*(1-alpha)))
    return 0 if j>H else H-j+1

def aci_full_streak(H,alpha0,alpha,gamma):
    if not 0<alpha<1 or gamma<=0:raise ValueError('feedback parameters')
    # Strict alpha < 1/(H+1) generates a full set in finite order statistic.
    if alpha0<1/(H+1):return 0
    return int(np.floor((alpha0-1/(H+1))/(gamma*(1-alpha))))+1

def budget(dmin,error,h0,margin):
    if min(dmin,error,h0,margin)<0 or margin==0:raise ValueError('units and strict margin')
    return dmin-error-h0-margin

def project_budget(center,threshold,h0,B):
    """Radial feasible retraction, not Euclidean projection. h0 is immutable floor."""
    if B<0:raise ValueError('no feasible protection')
    center=np.asarray(center,float);growth=max(0.,threshold-h0);cost=float(np.max(abs(center)))+growth
    factor=min(1.,B/cost) if cost>0 else 1.
    return center*factor,h0+growth*factor

def uniform_step(theta0,v,W,support_lower,drift_norm=0.):
    """Return max dimensionless step along v, conditional on support/truth containment."""
    theta0=np.asarray(theta0);v=np.asarray(v);W=np.asarray(W)
    norm2=float(v@W@v)
    if norm2<=1e-18:return 0.
    a=support_lower-float(v@W@theta0)-drift_norm*np.sqrt(norm2)
    return max(0.,2*a/norm2)

def exact_dual_lower(A,b,bounds,obj,multipliers):
    """Exact rational lower support for stored binary-float coefficients.

    For lambda>=0, L=-lambda^T b+min_box (obj+A^T lambda)^T x.
    Floating-point candidate multipliers need no exact stationarity.
    Fractions evaluate the algebra exactly for the stored data.
    """
    A=np.asarray(A,float);b=np.asarray(b,float);c=np.asarray(obj,float)
    F=Fraction.from_float;lam=np.maximum(0.,np.asarray(multipliers,float));terms=[]
    nonzero=np.flatnonzero(lam)
    L=-sum((F(float(lam[k]))*F(float(b[k])) for k in nonzero),Fraction(0))
    for j,(lo,hi) in enumerate(bounds):
        r=F(float(c[j]))+sum((F(float(A[k,j]))*F(float(lam[k])) for k in nonzero),Fraction(0))
        L+=min(r*F(float(lo)),r*F(float(hi)))
    # Conversion to closest double may round upward; nextafter toward -inf is conservative.
    return float(np.nextafter(float(L),-np.inf)),str(L)

def certified_support(problem,obj):
    """Solve primal, then verify conservative lower support using dual candidate and exact rational arithmetic."""
    A=problem['A'];b=problem['y'];bounds=problem['bounds'];obj=np.array(obj)
    start=perf_counter()
    r=linprog(obj,A_ub=A,b_ub=b,bounds=bounds,method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not r.success:return dict(status='infeasible' if r.status==2 else 'solver_failure',message=r.message,wall_s=perf_counter()-start)
    violation=max(float(np.max(A@r.x-b)),max(lo-v for v,(lo,hi) in zip(r.x,bounds)),max(v-hi for v,(lo,hi) in zip(r.x,bounds)),0.)
    lower,exact=exact_dual_lower(A,b,bounds,obj,-r.ineqlin.marginals)
    upper=float(obj@r.x);gap=upper-lower
    qualified=bool(violation<=1e-7 and -1e-10<=gap<=1e-7)
    return dict(status='qualified' if qualified else 'unqualified',lower=lower,primal=upper,dual_gap=gap,primal_violation=violation,
                exact_lower_rational=exact,primal_witness=r.x.tolist(),dual_multiplier=np.maximum(0.,-r.ineqlin.marginals).tolist(),wall_s=perf_counter()-start)

def projected_rank(H,N,scale=None):
    H=np.asarray(H,float);N=np.asarray(N,float)
    if scale is not None:H=H*np.asarray(scale)
    if N.size:
        u,s,_=np.linalg.svd(N,full_matrices=False);Q=u[:,s>max(1e-12,1e-10*np.linalg.norm(N))]
        H=H-Q@(Q.T@H)
    sv=np.linalg.svd(H,compute_uv=False);rank=int(np.sum(sv>max(1e-10,1e-9*np.linalg.norm(H))))
    return rank,sv
