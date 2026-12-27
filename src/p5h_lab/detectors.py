"""Causal conditional warning/attribution candidates. Independent force set vs observer-only warnings."""
from time import perf_counter
import numpy as np
from src.p5h_lab.intervals import Anchor,measurement_box,force_for,jacobian_torque,protection_state,C
from src.p5g_lab.bounds import project_budget

TIERS=('trusted','common','anchored')
def evaluate_reference(points,arm,d,settings,shadow):
    by={int(p['sequence']):p for p in points};n=len(d['t']);r=d['residuals']['gmo10'];h0=settings['thresholds']['gmo10'];h0_floor=C['threshold_floor_Nm']
    fixed=np.max(abs(r),axis=1)>h0
    anchor=Anchor();first_seq=None
    outputs={tier:dict(valid=np.zeros(n,bool),lo=np.full((n,arm.n),np.nan),hi=np.full((n,arm.n),np.nan),
               norm_low=np.full(n,np.nan),norm_high=np.full(n,np.nan),error_low=np.full(n,np.nan),error_high=np.full(n,np.nan),budget=np.full(n,np.nan),
               certain=np.zeros(n,bool),possible=np.zeros(n,bool),positive=np.zeros(n,bool),negative=np.zeros(n,bool),
               midpoint=np.zeros(n,bool),observable_budget=fixed.copy(),midpoint_score=np.full(n,np.nan),runtime_s=0.) for tier in TIERS}
    change=dict(valid=np.zeros(n,bool),lo=np.full((n,arm.n),np.nan),hi=np.full((n,arm.n),np.nan),positive=np.zeros(n,bool))
    raw_midpoint=np.zeros(n,bool);idx=0;start=perf_counter()
    # Iterate public points chronologically, including calibration observations preceding observer support.
    for p in points:
        t=p['t'];x=measurement_box(p)
        if anchor.first is None and x is not None:first_seq=int(p['sequence'])
        anchor.add(t,x)
        if idx>=n or int(p['sequence'])!=d['seq'][idx]:continue
        i=idx;idx+=1
        if 'force' in p and 'witness' in p:
            raw=(np.array(p['force'])+np.array(p['witness']))/2
            raw_midpoint[i]=np.max(abs(arm.tip_jac(p['q']).T@raw))>C['activity_Nm']
        for tier,y in outputs.items():
            tick=perf_counter();f=force_for(x,tier,anchor,t)
            if f is None:y['runtime_s']+=perf_counter()-tick;continue
            torque=jacobian_torque(arm,p['q'],f);c=protection_state(torque,r[i])
            y['valid'][i]=True;y['lo'][i]=torque.lo;y['hi'][i]=torque.hi
            for field,key in [('norm_low','low'),('norm_high','high'),('error_low','error_low'),('error_high','error_high'),('certain','certain'),('possible','possible'),('budget','budget')]:
                y[field][i]=c[key]
            # Convert the observable budget for the actually issued immutable fixed threshold.
            Bpub=c['budget']+h0_floor-h0;y['budget'][i]=Bpub
            y['positive'][i]=c['low']>C['activity_Nm'];y['negative'][i]=c['high']<=C['activity_Nm']
            midpoint=np.max(abs(arm.tip_jac(p['q']).T@f.mid));y['midpoint_score'][i]=midpoint;y['midpoint'][i]=midpoint>C['activity_Nm']
            if Bpub>=0:
                center,threshold=project_budget(shadow['center'][i],shadow['threshold'][i],h0,Bpub)
                y['observable_budget'][i]=np.max(abs(r[i]-center))>threshold
                assert fixed[i] and y['observable_budget'][i], 'observable budget cannot add an alarm below fixed anchor'
            y['runtime_s']+=perf_counter()-tick
        delta=anchor.change_at(t,x)
        if delta is not None:
            tau=jacobian_torque(arm,p['q'],delta);change['valid'][i]=True;change['lo'][i]=tau.lo;change['hi'][i]=tau.hi;change['positive'][i]=tau.norm_bounds()[0]>C['activity_Nm']
    assert idx==n
    alarms={'raw_force_midpoint':raw_midpoint,'fixed_or_raw_force_midpoint':fixed|raw_midpoint}
    for tier,y in outputs.items():
        positive=y['positive'];negative=y['negative'];midpoint=y['midpoint']
        alarms.update({tier+'_midpoint':midpoint,tier+'_fixed_or_midpoint':fixed|midpoint,tier+'_robust':positive,
                       tier+'_fixed_or_robust':fixed|positive,tier+'_triage':positive|(~negative&fixed),
                       tier+'_observable_budget':y['observable_budget']})
        assert np.array_equal(y['observable_budget'],fixed)
    return dict(tiers=outputs,alarms=alarms,change=change,initial_reference_seq=first_seq,anchor_samples=anchor.samples,
                anchor_interval_N=None if anchor.bias is None else anchor.bias.as_list(),anchor_inconsistent=anchor.failed,total_runtime_s=perf_counter()-start)

def score_reference(result,ext,r):
    active=np.max(abs(ext),axis=1)>C['activity_Nm'];truth=(np.max(abs(ext),axis=1)>=C['Dmin_Nm'])&(np.max(abs(r-ext),axis=1)<=C['E_Nm'])
    large=np.max(abs(ext),axis=1)>=C['Dmin_Nm'];out={}
    for tier,y in result['tiers'].items():
        valid=y['valid'];covered=valid&np.all((ext>=y['lo']-1e-9)&(ext<=y['hi']+1e-9),axis=1)
        certain=y['certain'];possible=y['possible'];positive=y['positive'];negative=y['negative'];n=len(valid)
        out[tier]=dict(samples=n,valid=int(valid.sum()),unavailable=int((~valid).sum()),coverage_count=int(covered.sum()),eligible=int(truth.sum()),large=int(large.sum()),
                       certain=int(certain.sum()),certain_true=int((certain&truth).sum()),false_certificate=int((certain&~truth).sum()),
                       possible_only=int((valid&possible&~certain).sum()),excluded=int((valid&~possible).sum()),false_exclusion=int((valid&~possible&truth).sum()),
                       eligible_unverified=int((truth&~certain).sum()),positive=int(positive.sum()),negative=int(negative.sum()),
                       false_positive=int((positive&~active).sum()),false_negative_cert=int((negative&active).sum()),
                       positive_active=int((positive&active).sum()),active=int(active.sum()),inactive=int((~active).sum()),
                       attribution_abstain=int((~positive&~negative).sum()),budget_nonnegative=int((valid&(y['budget']>=0)).sum()),
                       correct_budget_warning=int((valid&(y['budget']>=0)&y['observable_budget']).sum()),
                       positive_but_fixed_miss=int((positive&~y['observable_budget']).sum()),
                       runtime_s=y['runtime_s'],mean_torque_width_Nm=float(np.mean(y['hi'][valid]-y['lo'][valid])) if valid.any() else None)
    return out
