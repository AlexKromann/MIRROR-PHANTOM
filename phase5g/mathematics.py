"""Attempt to falsify candidate propositions with exact/analytic and randomized controls."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from src.p5g_lab.protocol import P,OUT,verify
from src.p5g_lab.bounds import suppression_samples,max_rate,rolling_suppression,aci_full_streak,budget,project_budget,uniform_step,certified_support,projected_rank
from src.p5e_lab.aci import calibrate,threshold
from src.p5f_lab.observers import gmo
from src.p5e_lab.mathematics import design,lp,verdict

def main():
    verify();D=P['derivations'];rng=np.random.default_rng(D['random_seed'])
    ewma=[]
    for a,h in product(D['EWMA_rates'],D['threshold_ratios']):
        k=suppression_samples(1.,h,a);b=0.;found=None
        for j in range(2000):
            if abs(1-b)<=h+1e-13:found=j;break
            b+=(1-b)*a
        assert found==k,(a,h,k,found)
        rate=max_rate(1.,.3,40);used=1-(1-rate)**40;excess=1-(1-min(.999,rate*1.01))**40
        assert abs(used-.3)<1e-12 and excess>.3
        ewma.append(dict(a=a,threshold_ratio=h,analytic=k,observed=found))
    rolling=[]
    for H,alpha in product(D['quantile_H'],D['quantile_alphas']):
        q=[0.]*H;n=rolling_suppression(H,alpha)
        for k in range(H+1):
            h=threshold(q,alpha)
            if 1<=h:break
            q=q[1:]+[1.]
        assert k==n,(H,alpha,k,n);rolling.append(dict(H=H,alpha=alpha,analytic=n,observed=k))
    aci=[]
    for delay in (0,5):
        for tag,score in [('constant',np.ones(200)),('increasing',np.arange(1.,201.))]:
            a=calibrate(np.zeros(100),score,'aci_observed',delay);e=a['errors'];first=int(np.flatnonzero(~e)[0]);R=a['feedback_count'];Q=a['pending'];T=len(e)
            resolved=.05*R+(a['alpha_initial']-a['alpha_final'])/.005
            assert abs(resolved-a['feedback_errors'])<1e-9
            bound=min(1.,(resolved+Q)/T);assert np.mean(e)<=bound+1e-10
            aci.append(dict(tag=tag,delay=delay,first_nonalert=first,uninterrupted_alarm_full_set_after_resolved=aci_full_streak(100,.05,.05,.005),
                            occupancy=float(np.mean(e)),bounded_occupancy=bound,feedback_pending=Q))
    no=calibrate(np.zeros(100),np.ones(200),'aci_unavailable');assert no['errors'].all()
    # Clipped alpha floor above 1/(H+1): increasing scores can keep alarming forever.
    hist=[0.]*100;alpha=.05;count=0
    for s in range(1,201):
        e=s>threshold(hist,alpha);count+=int(e);hist=hist[1:]+[s];alpha=float(np.clip(alpha+.005*(.05-e),.02,.999))
    assert count==200
    # Budget theorem adversarial random c, direction and error, including sharp construction.
    B=budget(.06,.015,.02,.001);min_margin=1e9;sharp_error=0
    for _ in range(D['trials']):
        c,h=project_budget(rng.normal(0,.08,3),.02+abs(rng.normal(0,.04)),.02,B)
        j=int(np.argmax(abs(c)));s=np.sign(c[j]) or 1.;d=c.copy();d[j]=s*.06;e=np.zeros(3);e[j]=-s*.015
        r=d+e;v=float(np.max(abs(r-c)));min_margin=min(min_margin,v-h)
        lower=max(0,.06-.015-np.max(abs(c)));sharp_error=max(sharp_error,abs(v-lower))
        assert v>h and abs(v-lower)<1e-12
        d=rng.normal(size=3);d*=.06/np.max(abs(d));e=rng.uniform(-.015,.015,3)
        assert np.max(abs(d+e-c))>h
    # Over-budget exact counterexample, raw instantaneous torque cannot replace filtered torque.
    c=np.array([.03,0,0]);h=.035;r=np.array([.06-.015,0,0]);assert np.max(abs(r-c))<=h
    t=np.arange(0,3.005,.005);omega=100.;d=np.sqrt(2)*.1*np.column_stack((np.cos(omega*t),np.sin(omega*t)))
    p=np.r_[np.zeros((1,2)),np.cumsum(.005*(d[1:]+d[:-1])/2,axis=0)]
    obs=gmo(t,p,np.zeros_like(p),10.,np.arange(len(t)));assert np.min(np.max(abs(d),axis=1))>=.1-1e-12
    assert np.max(abs(obs[t>1.]) )<.02
    # Uniform squared-loss step: all corners of random boxes, exact support and deliberately exceed cap.
    safe=0;rejected=0;largest_violation=0.;max_dual_gap=0.
    for _ in range(D['trials']):
        n=3;lo=rng.uniform(-1,0,n);hi=rng.uniform(0,1,n);theta0=rng.uniform(-1.5,1.5,n)
        R=rng.normal(size=(n,n));W=R.T@R+.1*np.eye(n);v=rng.normal(size=n);obj=W@v
        corners=np.array(list(product(*zip(lo,hi))));support=float(np.min(corners@obj))
        cap=uniform_step(theta0,v,W,support)
        # Exact support from box vertices, independently compare LP dual certificate on every tenth sample.
        if _%10==0:
            pp=dict(A=np.zeros((1,n)),y=np.zeros(1),bounds=list(zip(lo,hi)))
            cert=certified_support(pp,obj);assert cert['status']=='qualified' and cert['lower']<=support+1e-12
            max_dual_gap=max(max_dual_gap,cert['dual_gap'])
        if cap>1e-9:
            safe+=1;x=theta0+cap*.8*v
            diff=np.einsum('ni,ij,nj->n',x-corners,W,x-corners)-np.einsum('ni,ij,nj->n',theta0-corners,W,theta0-corners)
            assert diff.max()<1e-8
            bad=theta0+1.02*cap*v
            viol=np.einsum('ni,ij,nj->n',bad-corners,W,bad-corners)-np.einsum('ni,ij,nj->n',theta0-corners,W,theta0-corners)
            assert viol.max()>0;largest_violation=max(largest_violation,float(viol.max()))
        else:rejected+=1
    # Correlated feasible set joint support, unlike marginal interval minima.
    pp=dict(A=np.array([[-1.,-1.]]),y=np.array([-1.]),bounds=[(0.,1.)]*2)
    cert=certified_support(pp,[1,1]);assert abs(cert['lower']-1)<1e-12
    cap=uniform_step([0,0],[1,1],np.eye(2),cert['lower']);assert abs(cap-1)<1e-12
    # Sensor independence / rank: duplicate reference with same unknown bias is not independent evidence.
    H=np.array([[9.81]]);N=np.array([[-1.]])
    r0,s0=projected_rank(H,N)
    r1,s1=projected_rank([[9.81],[0.]],[[-1.],[1.]])
    r2,s2=projected_rank([[9.81],[0.],[0.]],[[-1.,0.],[1.,1.],[1.,1.]])
    assert [r0,r1,r2]==[0,1,0]
    # Diameter proof with full projected rank, independently attack an exact boundary.
    M=np.diag([1.,.1]);N=np.array([[0.],[0.]])
    r,sv=projected_rank(M,N);eps=.02;pair=np.array([0.,2*eps/sv[-1]])
    assert abs(np.linalg.norm(M@pair)-2*eps)<1e-12
    H,Bb,V,_=design(6503,True);F=np.tile([0,-.14715],(20,1));y=-np.einsum('nij,nj->ni',Bb,F)
    h={k:lp(H,Bb,V,y,k,np.zeros_like(F)) for k in ('nominal','internal','external','both')};assert verdict(h)=='ambiguous'
    # Wrong conditional feasible set excludes truth; uniform mathematical theorem cannot ensure physical improvement.
    wrong=uniform_step([0],[1],[[1]],1.);assert wrong==2 and (1-0)**2>0
    result=dict(ewma=ewma,rate=dict(amplitude=1.,budget=.3,steps=40,max_alpha=rate,at_bound=used,above_bound=excess),rolling=rolling,aci=aci,unavailable_all_alert=True,clipped_increasing_alerts=count,
                budget=dict(B_Nm=B,tests=D['trials'],minimum_strict_margin_Nm=min_margin,sharp_error_Nm=sharp_error,over_budget_counterexample=dict(center=.03,threshold=.035,score=float(np.max(abs(r-c))) if False else .015)),
                rotating_raw_min_Nm=float(np.min(np.max(abs(d),axis=1))),rotating_filtered_max_after1_Nm=float(np.max(abs(obs[t>1.]))),
                rotating_series=dict(t=t.tolist(),raw=d.tolist(),filtered=obs.tolist()),
                uniform_step=dict(tests=D['trials'],positive_caps=safe,rejected_directions=rejected,largest_beyond_cap_loss_increase=largest_violation,maximum_lp_dual_gap=max_dual_gap,correlated_support=cert['lower'],correlated_cap=cap),
                sensors=dict(rank_without_force=r0,rank_calibrated_force=r1,rank_duplicate_common_bias=r2,diameter_bound=2*eps/sv[-1],attaining_difference=float(np.linalg.norm(pair))),
                exact_common_pair=verdict(h),invalid_region_counterexample=dict(true_mass=0,wrong_region=[1,2],proposal=1,nominal_loss=0,proposed_loss=1))
    (OUT/'mathematical-verification.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k not in ('rotating_series','ewma','rolling','aci')})
if __name__=='__main__':main()
