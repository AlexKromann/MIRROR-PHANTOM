"""Independent support enumeration, causal interval and ambiguity falsification."""
import json
from itertools import product
import numpy as np
from src.p5h_lab.protocol import OUT,P,verify
from src.p5h_lab.bounds import worst_noalarm,average_error_support,exact_min_torque,convex_projection
from src.p5h_lab.intervals import Box,protection_state,measurement_box,Anchor,force_for,jacobian_torque
from src.p5_lab.rigid import arm_for

def main():
    verify();rng=np.random.default_rng(P['math']['seed']);maxerr=0.;maxavgerr=0.;box_enclosure_misses=0;strict_cases=0;gap=0.
    for k in range(P['math']['trials']):
        n=3;m=2;z=rng.normal(size=n);h=rng.uniform(0,.4,n);ec=rng.normal(size=n);G=rng.normal(size=(n,m));L=rng.normal(size=(2,n))
        exact=worst_noalarm(z,h,ec,G,L)
        vertices=np.array([z+h*np.array(s)-ec-G@np.array(g) for s in product((-1,1),repeat=n) for g in product((-1,1),repeat=m)])
        brute=float(np.max(abs(vertices@L.T)));maxerr=max(maxerr,abs(exact-brute));assert abs(exact-brute)<1e-10
        # A threshold class above worst no-alert support is protected; at equality vertex denies strict detection.
        assert exact+1e-5>brute and exact-1e-5<brute
        theta=rng.normal(size=2);gen=rng.normal(size=(2,2));bc=rng.normal(size=n);bg=rng.normal(size=(n,1));H=rng.normal(size=(3,n,2));a=rng.uniform(.1,1.,3);a/=a.sum();w=rng.normal(size=n);rad=rng.uniform(0,.1,(3,n))
        analytic=average_error_support(a,w,H,theta,gen,bc,bg,rad)
        brute=-np.inf
        for sg in product((-1.,1.),repeat=2):
            for sb in (-1.,1.):
                vals=np.array([H[j]@(theta+gen@sg)+bc+bg[:,0]*sb+np.sign(w)*rad[j] for j in range(3)])
                brute=max(brute,float((a@vals)@w))
        maxavgerr=max(maxavgerr,abs(analytic-brute));assert abs(analytic-brute)<1e-10
        # Independent sampled torque containment for known planar geometry, bounded raw q and force.
        arm=arm_for(3,.87);q=rng.uniform(-np.pi,np.pi,3);fc=rng.uniform(-.4,.4,2);maxrad=rng.uniform(0,.10,2);f=Box(fc-maxrad,fc+maxrad)
        outer=jacobian_torque(arm,q,f);true=arm.tip_jac(q+rng.uniform(-.0004,.0004,3)).T@(fc+rng.uniform(-1,1,2)*maxrad)
        box_enclosure_misses+=not outer.contains(true)
        # LP exact nominal norm is tighter or equal to independent component lower bound.
        if k%10==0:
            J=arm.tip_jac(q).T;lower=f.image(J).norm_bounds()[0];minimum=exact_min_torque(J,f);assert lower<=minimum+1e-10
            if minimum>lower+1e-7:strict_cases+=1
            gap=max(gap,minimum-lower)
    assert box_enclosure_misses==0
    # Correlated affine torque line d=(x,1-x), box [0,1]^2 would permit zero incorrectly.
    f=Box(np.array([0.,1.]),np.array([1.,1.]));J=np.array([[1.,0.],[-1.,1.]])
    lower=f.image(J).norm_bounds()[0];exact=exact_min_torque(J,f);assert lower==0 and abs(exact-.5)<1e-10
    # Scalar anisotropic support recovers Phase5G; directional class can be protected in one coordinate.
    base=worst_noalarm([.005,.0],[.020,.020],np.zeros(2),np.diag([.015,.015]),np.eye(2))
    directional=worst_noalarm([.005,.0],[.020,.020],np.zeros(2),np.diag([.005,.05]),np.array([[1.,0.]]))
    all_dirs=worst_noalarm([.005,.0],[.020,.020],np.zeros(2),np.diag([.005,.05]),np.eye(2))
    assert abs(base-.040)<1e-12 and directional<all_dirs
    # Constant common shift never averages away, opposite known regressor cancels shared parameter uncertainty.
    a=np.ones(2)/2;w=np.array([1.]);H=np.array([[[1.]],[[-1.]]])
    s=average_error_support(a,w,H,np.zeros(1),np.array([[.1]]),np.zeros(1),np.array([[.03]]),np.full((2,1),.01))
    assert abs(s-.04)<1e-12
    # Identical measured worlds with different physical force and common bias at all time.
    y=np.array([.15,-.08]);p={'force':y,'witness':y};x=measurement_box(p);A=Anchor();A.add(0.,x)
    general=force_for(x,'common',A,.1);assert general.contains(y) and general.contains(np.zeros(2))
    anchored=force_for(x,'anchored',A,.25);assert anchored.contains(np.zeros(2)) and not anchored.contains(y)
    assert A.change_at(.25,x).contains(np.zeros(2))
    # Convex hull criterion: theta0 not an element yet inside convex hull; and bona fide separation.
    inside=convex_projection([[-1.],[1.]],[0.]);outside=convex_projection([[1.,0.],[0.,1.],[1.,1.]],[0.,0.])
    assert inside['status']=='no_certified_direction' and outside['status']=='outside' and outside['cap']>0
    V=np.array([[1.,0.],[0.,1.],[1.,1.]]);v=np.array(outside['direction']);assert np.max(np.sum((V-v)**2,axis=1)-np.sum(V**2,axis=1))<0
    # Range cert excludes under-amplitude or error mismatch; cannot identify within ambiguous torque box.
    cert=protection_state(Box(np.array([.062,.001]),np.array([.070,.003])),np.array([.065,.002]))
    unknown=protection_state(Box(np.array([-.08,-.01]),np.array([.08,.01])),np.array([.065,.002]))
    impossible=protection_state(Box(np.array([-.01,-.01]),np.array([.01,.01])),np.array([0.,0.]))
    assert cert['certain'] and unknown['possible'] and not unknown['certain'] and not impossible['possible']
    out=dict(random_trials=P['math']['trials'],max_noalarm_support_error=maxerr,max_joint_average_support_error=maxavgerr,torque_box_enclosure_misses=box_enclosure_misses,
             nominal_LP_tests=100,nominal_LP_strict_tighten_count=strict_cases,nominal_LP_max_tightening_Nm=gap,correlated_line=dict(box_lower=lower,exact_lower=exact),
             phase5g_recovery=base,directional_anisotropic=directional,all_directions_anisotropic=all_dirs,average_shared_bias_support=s,
             exact_reference_pair=dict(measured=y.tolist(),general_box=general.as_list(),force_world=y.tolist(),bias_world=[0.,0.],wrong_anchor_box=anchored.as_list()),
             convex_hull_inside=inside,convex_hull_outside=outside,certificate=cert,ambiguous=unknown,excluded=impossible)
    (OUT/'mathematical-verification.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main()
