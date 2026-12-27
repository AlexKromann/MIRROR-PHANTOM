"""Shadow-only mechanical candidate from causal parameter sets; exact dual lower support."""
from time import perf_counter
import numpy as np
from scipy.optimize import lsq_linear
from src.p5g_lab.protocol import P
from src.p5g_lab.bounds import certified_support,uniform_step
from src.p5f_lab.regions import problem,interval,minimum_force,matrix
C=P['adaptation']

def mass_region(blocks,points,n,tier,force_intervals=True):
    start=perf_counter();p=problem(blocks,points,n,tier)
    if p is None:return dict(status='unavailable')
    m=np.eye(p['A'].shape[1])[0];low=certified_support(p,m);negative_hi=certified_support(p,-m)
    old=interval(p,m)
    result=dict(status='unqualified',lower_certificate=low,upper_certificate=negative_hi,independent_slab_generator=old)
    if all(v['status']=='qualified' for v in (low,negative_hi)) and old['status']=='feasible' and old['agree']:
        lo=max(0.,low['lower']);hi=min(.25,-negative_hi['lower'])
        if lo>hi:return dict(status='unqualified',reason='inverted certified interval',**{k:v for k,v in result.items() if k!='status'})
        result.update(status='qualified',interval_kg=[lo,hi],diameter_kg=hi-lo,mechanical_required=bool(lo>C['mass_resolution_kg']))
        force=minimum_force(p);result['min_force_epigraph']=force
        result['external_required']=bool(force['status']==0 and force['value']>C['force_necessity_threshold_N']+1e-7)
        # Strengthen the necessity check with a conservative dual lower certificate.
        N=p['A'].shape[1];K=p['nblocks'];A=np.column_stack((p['A'],np.zeros(len(p['A']))));r=[]
        for j in range(2,2+2*K):
            for side in (-1,1):
                q=np.zeros(N+1);q[j]=side;q[-1]=-1;r.append(q)
        augmented=dict(A=np.vstack((A,r)),y=np.r_[p['y'],np.zeros(len(r))],bounds=p['bounds']+[(0.,.6)])
        c=np.eye(N+1)[-1];ep=certified_support(augmented,c);result['force_support_certificate']=ep
        result['external_required']=bool(ep['status']=='qualified' and ep['lower']>C['force_necessity_threshold_N'])
        if force_intervals:
            axes=[]
            for j in range(2):
                q=np.zeros(N);q[2+j:2+2*K:2]=1/K;a=certified_support(p,q);b=certified_support(p,-q)
                axes.append(dict(status='qualified',interval_N=[a['lower'],-b['lower']],lower=a,upper=b) if a['status']==b['status']=='qualified' else dict(status='unqualified',lower=a,upper=b))
            result['mean_force_axes']=axes
    elif low['status']=='infeasible' or negative_hi['status']=='infeasible':result['status']='infeasible'
    result['wall_s']=perf_counter()-start
    return result

def proposals(blocks,points,n):
    train=[b for b in blocks if b['t']<=C['cutoff_s']];test=[b for b in blocks if b['start']>=C['cutoff_s']]
    if len(train)<3 or not test:return dict(status='unavailable',reason='causal blocks')
    seq=train[-1]['sequence'];prefix=[p for p in points if p['sequence']<=seq]
    X,y=matrix(train,'independent_torque');s=np.maximum(np.sqrt(np.mean(X*X,axis=0)),1e-6)
    bounds=(np.array([0.,0.,-.6,-.6])*s,np.array([.25,.035,.6,.6])*s)
    fit=lsq_linear(X/s,y,bounds=bounds,tol=1e-10);theta=fit.x/s;v=float(theta[0])
    if not fit.success:return dict(status='unavailable',reason='bounded fit')
    regions={k:mass_region(train,prefix,n,k) for k in ('torque_only','trusted_reference','faultaware_reference')}
    candidates={'nominal':0.,'unrestricted_bounded_LS':v}
    for k,r in regions.items():
        cap=0.;low=0.
        if r['status']=='qualified':
            low=r['interval_kg'][0];cap=uniform_step([0.],[v],[[1.]],v*low) if v>1e-10 else 0.
        r['directional_max_alpha']=cap
        candidates[k+'_nonincrease']=min(v,cap*v)
        candidates[k+'_no_overshoot']=min(v,max(0.,low))
    r=regions['faultaware_reference'];eligible=bool(r['status']=='qualified' and r['diameter_kg']<=C['mass_width_target_kg'] and r['mechanical_required'] and all(x['status']=='qualified' for x in r.get('mean_force_axes',[])))
    candidates['evidence_qualified']=candidates['faultaware_reference_no_overshoot'] if eligible else 0.
    # Freeze candidates before scoring or later checking.
    return dict(status='completed',regions=regions,proposals=candidates,train_coefficients=theta.tolist(),train_blocks=len(train),test_blocks=len(test),prefix_end_s=train[-1]['t'],
                eligibility=eligible,adaptation='HOLD')

def score_proposals(r,blocks,points,n,truth_mass,z):
    if r['status']!='completed':return r
    train=[b for b in blocks if b['t']<=C['cutoff_s']];test=[b for b in blocks if b['start']>=C['cutoff_s']]
    X,y=matrix(test,'independent_torque');theta=np.array(r['train_coefficients']);theta[0]=0.;baseline=float(np.sqrt(np.mean((X@theta-y)**2)))
    # Ground truth mean force on the completed prefix is scoring-only.
    force=[]
    for b in train:
        ix=np.flatnonzero((z['t']>=b['start']-1e-5)&(z['t']<=b['t']+1e-5));t=z['t'][ix]
        force.append(np.trapezoid(z['force'][ix],x=t,axis=0)/(t[-1]-t[0]))
    average=np.mean(force,axis=0);prefix_force=bool(np.max(abs(z['force'][z['t']<=r['prefix_end_s']]))>.05)
    for tier,region in r['regions'].items():
        if region['status']!='qualified':continue
        lo,hi=region['interval_kg'];region['covers_truth']=bool(lo-1e-10<=truth_mass<=hi+1e-10);region['narrow']=hi-lo<=.05
        region['truth_mass_kg']=truth_mass
        region['force_axis_coverage']=[bool(a['status']=='qualified' and a['interval_N'][0]-1e-8<=f<=a['interval_N'][1]+1e-8) for a,f in zip(region['mean_force_axes'],average)]
        region['false_mechanical_required']=bool(region['mechanical_required'] and truth_mass==0)
        region['false_external_required']=bool(region['external_required'] and not prefix_force)
    rows={}
    for k,v in r['proposals'].items():
        theta=np.array(r['train_coefficients']);theta[0]=v;pred=float(np.sqrt(np.mean((X@theta-y)**2)));loss=(v-truth_mass)**2
        rows[k]=dict(proposed_mass_kg=v,issued_shadow=bool(v>1e-8),mass_abs_error_kg=abs(v-truth_mass),squared_loss_change_kg2=loss-truth_mass**2,
                     harmful=bool(loss>truth_mass**2+1e-12),false_mechanical_change=bool(truth_mass==0 and v>.025),future_prediction_RMSE_Nm=pred,prediction_worse_than_nominal=bool(pred>baseline+1e-10))
    later=mass_region(blocks,points,n,'faultaware_reference',False);a=r['proposals']['evidence_qualified'];rollback=bool(a>0 and (later['status']!='qualified' or rows['evidence_qualified']['prediction_worse_than_nominal']))
    rows['evidence_qualified_final_after_rollback']=dict(rows['evidence_qualified'])
    if rollback:rows['evidence_qualified_final_after_rollback']=dict(rows['nominal'])
    r.update(scores=rows,nominal_future_RMSE_Nm=baseline,later_region=later,rollback=rollback,post_validation_shadow_mass_kg=0. if rollback else a,truth_mass_kg=truth_mass,truth_mean_force_N=average.tolist())
    return r
