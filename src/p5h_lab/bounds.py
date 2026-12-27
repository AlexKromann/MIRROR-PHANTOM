"""Set-based generalization of Phase5G and exact conditional adaptation existence."""
import numpy as np
from scipy.optimize import minimize,linprog

def support_zonotope(direction,center,generators):
    w=np.asarray(direction);return float(w@center+np.sum(abs(w@generators)))

def worst_noalarm(center,threshold,error_center,error_generators,directions):
    """Exact maximum of ||L d||∞ over d in z+[-h,h]−E, compact zonotope E.
    Result is joint support; correlated/asymmetric errors need no independence assumption.
    A strict alarm protects all ||L d||∞≥D iff this maximum is strictly less than D.
    """
    z=np.asarray(center);h=np.broadcast_to(threshold,z.shape);L=np.asarray(directions)
    if np.any(h<0):raise ValueError('threshold must be nonnegative')
    return max(float(w@z+abs(w)@h+support_zonotope(-w,error_center,error_generators)) for l in L for w in (l,-l))

def average_error_support(weights,direction,H,theta_center,theta_generators,bias_center,bias_gen,noise_radius):
    """Support of average error with joint shared mechanical coefficients, common bias and per-sample noise.
    Endpoint coefficients H carry correct units of torque per parameter.
    """
    a=np.asarray(weights);w=np.asarray(direction);H=np.asarray(H)
    if np.any(a<0) or not np.isclose(a.sum(),1):raise ValueError('normalized nonnegative weights')
    projected=np.einsum('t,tnm,n->m',a,H,w)
    return support_zonotope(projected,theta_center,theta_generators)+support_zonotope(w,bias_center,bias_gen)+float(np.sum(a*(np.asarray(noise_radius)@abs(w))))

def exact_min_torque(J,box):
    """Nominal Jacobian zonotope exact infinity-norm minimum by an independent epigraph LP.
    Used for verification, not the real-time outer-box detector.
    """
    J=np.asarray(J);n=J.shape[0];A=np.vstack([np.column_stack([J,-np.ones(n)]),np.column_stack([-J,-np.ones(n)])])
    r=linprog([0.]*J.shape[1]+[1.],A_ub=A,b_ub=np.zeros(2*n),bounds=list(zip(box.lo,box.hi))+[(0,None)],method='highs')
    if not r.success:raise RuntimeError(r.message)
    return float(r.fun)

def convex_projection(vertices,nominal):
    """Numerical independent convex hull projection in weighted coordinates.
    A strictly outside point admits a uniform strict improving direction; numerical ambiguity HOLD.
    """
    X=np.asarray(vertices,float);x0=np.asarray(nominal,float)
    k=len(X)
    def cost(w):return float(np.sum((w@X-x0)**2))
    def derivative(w):return 2*X@(w@X-x0)
    r=minimize(cost,np.ones(k)/k,jac=derivative,method='SLSQP',bounds=[(0,1)]*k,
               constraints={'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(k)},options={'ftol':1e-12,'maxiter':500})
    if not r.success:return dict(status='unavailable')
    p=r.x@X;v=p-x0;support=float(np.min((X-x0)@v));den=float(v@v)
    # Do not infer separation from primal distance alone; check a separating support directly.
    return dict(status='outside' if support>1e-9 and den>1e-9 else 'no_certified_direction',distance=float(np.sqrt(den)),direction=v.tolist(),support=support,cap=max(0.,2*support/den) if den>1e-12 else 0.)
