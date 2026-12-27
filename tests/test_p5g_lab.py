import numpy as np
from src.p5g_lab.bounds import budget,project_budget,max_rate,suppression_samples,rolling_suppression,aci_full_streak,certified_support,uniform_step,projected_rank
from src.p5g_lab.detectors import shadow

def test_disturbance_budget_and_sharp_failure():
    B=budget(.06,.015,.02,.001)
    for h in [.02,.04,.2]:
        c,q=project_budget([.04,-.03],h,.02,B)
        assert np.max(np.abs(c))+q-.02<=B+1e-12
        d=np.array([.06,0.]);e=np.array([-.015,0.])
        assert np.max(abs(d+e-c))>q
    assert np.max(abs(np.array([.045,0])-np.array([.025,0])))<=.02000001

def test_ewma_and_rolling_limits():
    a=max_rate(1.,.3,40)
    assert abs(1-(1-a)**40-.3)<1e-12
    k=suppression_samples(1.,.2,.05)
    assert .95**k<=.2<.95**(k-1)
    assert rolling_suppression(100,.05)==5
    assert aci_full_streak(100,.05,.05,.005)==9

def test_joint_support_certifies_conservative_update():
    p=dict(A=np.array([[-1.,-1.]]),y=np.array([-1.]),bounds=[(0.,1.)]*2)
    cert=certified_support(p,[1,1])
    assert cert['status']=='qualified' and cert['lower']<=1
    assert abs(uniform_step([0,0],[1,1],np.eye(2),cert['lower'])-1)<1e-12
    assert uniform_step([0],[1],[[1]],0)==0
    assert projected_rank([[9.81],[0],[0]],[[-1,0],[1,1],[1,1]])[0]==0

def test_causal_shadow_bound_prefix_and_gap():
    t=np.arange(400)*.005;seq=np.arange(len(t));r=np.full((len(t),2),.1)
    seq[200:]+=1
    full=shadow(t,r,.02,[.01]*100,'joint_budget',.024,seq=seq)
    pre=shadow(t[:100],r[:100],.02,[.01]*100,'joint_budget',.024,seq=seq[:100])
    for k in ('alarms','center','threshold','spent'):
        np.testing.assert_array_equal(full[k][:100],pre[k])
    assert full['alarms'].all() and full['resets']==1 and full['spent'][200]==0
    blocked=shadow(t,r,.02,[.01]*100,'joint_budget',-.005,seq=seq)
    assert not blocked['certifiable'] and blocked['blocked']==len(t)
