import numpy as np
from src.p5h_lab.bounds import worst_noalarm,average_error_support,exact_min_torque,convex_projection
from src.p5h_lab.intervals import Box,Anchor,measurement_box,force_for,jacobian_torque,protection_state
from src.p5h_lab.detectors import evaluate_reference
from src.p5_lab.rigid import arm_for

def test_joint_error_support_and_correlated_torque():
    J=np.array([[1.,0.],[-1.,1.]])
    f=Box(np.array([0.,1.]),np.array([1.,1.]))
    assert f.image(J).norm_bounds()[0]==0
    assert exact_min_torque(J,f)==.5
    assert abs(worst_noalarm([.005,0],.02,np.zeros(2),np.diag([.015,.015]),np.eye(2))-.04)<1e-12
    assert abs(average_error_support([.5,.5],[1.],np.array([[[1.]],[[-1.]]]),np.zeros(1),np.array([[.1]]),np.zeros(1),np.array([[.03]]),np.full((2,1),.01))-.04)<1e-12

def test_common_bias_duplicate_and_anchor_contract():
    p={'force':np.array([.15,-.08]),'witness':np.array([.15,-.08])};x=measurement_box(p);a=Anchor();a.add(0.,x)
    broad=force_for(x,'common',a,.25);anchored=force_for(x,'anchored',a,.25)
    assert broad.contains(p['force']) and broad.contains(np.zeros(2))
    assert anchored.contains(np.zeros(2)) and not anchored.contains(p['force'])
    assert measurement_box({'force':[0.,0.],'witness':[.1,0.]}) is None
    assert a.change_at(.25,x).contains(np.zeros(2))

def test_protection_status_and_convex_hull():
    r=np.array([.065,.002]);yes=protection_state(Box(np.array([.062,.001]),np.array([.07,.003])),r)
    unknown=protection_state(Box(np.array([-.08,-.01]),np.array([.08,.01])),r)
    assert yes['certain'] and unknown['possible'] and not unknown['certain']
    assert convex_projection([[-1.],[1.]],[0.])['status']=='no_certified_direction'
    assert convex_projection([[1.,0.],[0.,1.]],[0.,0.])['status']=='outside'

def test_reference_prefix_and_observable_budget_equivalence():
    arm=arm_for(2);n=70;t=np.arange(n)*.005
    points=[dict(sequence=i,t=s,q=np.array([-np.pi/2,0.]),force=np.array([0. if s<.25 else .25,0.]),witness=np.array([0. if s<.25 else .25,0.])) for i,s in enumerate(t)]
    residual=np.array([np.zeros(2) if s<.25 else np.array([.09,.04]) for s in t])
    d=dict(t=t,seq=np.arange(n),residuals={'gmo10':residual});s={'thresholds':{'gmo10':.02}}
    shadow={'center':np.full((n,2),.01),'threshold':np.full(n,.03)}
    full=evaluate_reference(points,arm,d,s,shadow);m=60
    pre=evaluate_reference(points[:m],arm,dict(t=t[:m],seq=np.arange(m),residuals={'gmo10':residual[:m]}),s,{k:v[:m] for k,v in shadow.items()})
    for name in full['alarms']:
        np.testing.assert_array_equal(full['alarms'][name][:m],pre['alarms'][name])
    for tier in full['tiers']:
        np.testing.assert_allclose(full['tiers'][tier]['lo'][:m],pre['tiers'][tier]['lo'],equal_nan=True)
        np.testing.assert_array_equal(full['tiers'][tier]['observable_budget'],np.max(abs(residual),axis=1)>.02)
    assert full['tiers']['anchored']['positive'][-1]
