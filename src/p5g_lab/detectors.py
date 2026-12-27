"""Disturbance-preservation budget candidates, evaluated only as shadow warnings."""
from time import perf_counter
from collections import deque
import numpy as np
from src.p5g_lab.protocol import P
from src.p5g_lab.bounds import budget,project_budget
from src.p5e_lab.aci import threshold,calibrate
from src.p5f_lab.observers import amplitude,detector_bank as prior_detectors,latch,cusum

C=P['detection']
def shadow(t,r,h0,dev_history,mode,B,permit=None,seq=None):
    """State issued before current sample update. Never modifies plant or nominal dynamics.
    Anchor c0=0, h0 immutable. A reference gate concerns only shadow calibration.
    """
    r=np.asarray(r,float);t=np.asarray(t);n=len(t);cent=np.zeros(r.shape[1]);h=h0
    hist=deque(dev_history,maxlen=C['threshold_history']);initial=list(hist)
    alarm=[];centers=[];thresholds=[];spent=[];updates=0;blocked=0;resets=0
    eligible=B>=0;bounded=mode!='unbounded_center'
    if permit is None:permit=np.ones(n,bool)
    start=perf_counter()
    for k in range(n):
        dt=t[k]-t[k-1] if k else 0.
        if k and (dt<=0 or (seq is not None and seq[k]!=seq[k-1]+1)):
            cent=np.zeros_like(cent);h=h0;hist=deque(initial,maxlen=C['threshold_history']);resets+=1;dt=0.
        score=float(np.max(abs(r[k]-cent)))
        alarm.append(score>h);centers.append(cent.copy());thresholds.append(h);spent.append(float(np.max(abs(cent)))+max(0.,h-h0))
        if not permit[k] or (bounded and not eligible):
            blocked+=1;continue
        hist.append(score)
        prop_c=cent.copy();prop_h=h
        if mode in ('unbounded_center','bounded_center','joint_budget'):
            gain=-np.expm1(-C['center_rate_s_inv']*dt);prop_c=cent+gain*(r[k]-cent)
        if mode in ('bounded_threshold','joint_budget'):
            prop_h=max(h0,threshold(hist,C['alpha_target']))
            # An unconstrained conformal full set cannot be issued under a finite cap.
            if not np.isfinite(prop_h):prop_h=h0+max(0.,B)
        if bounded:prop_c,prop_h=project_budget(prop_c,prop_h,h0,B)
        cent=prop_c;h=prop_h;updates+=1
    out=dict(alarms=np.array(alarm,bool),center=np.array(centers),threshold=np.array(thresholds),spent=np.array(spent),
             budget=float(B),certifiable=bool(eligible and bounded),updates=updates,blocked=blocked,resets=resets,wall_s=perf_counter()-start)
    if out['certifiable']:assert np.max(out['spent'],initial=0.)<=B+1e-12
    return out

def reference_gate(points,seq,bias):
    by={p['sequence']:p for p in points};mask=[]
    for k in seq:
        p=by[k]
        if 'force' not in p or 'witness' not in p:mask.append(False);continue
        f=np.array(p['force']);g=np.array(p['witness'])
        agree=np.max(abs(f-g))<=2*C['force_measurement_error_N']
        safe=max(np.max(abs(f)),np.max(abs(g)))+C['force_measurement_error_N']+bias<=C['quiet_force_component_limit_N']
        mask.append(bool(agree and safe))
    return np.array(mask)

def bank(d,settings,points):
    r=d['residuals']['gmo10'];t=d['t'];seq=d['seq'];h0=settings['thresholds']['gmo10'];B=budget(C['protected_disturbance_norm_min_Nm'],C['declared_total_error_Nm'],h0,C['strict_margin_Nm'])
    base=prior_detectors(d,settings);alarms={k:v for k,v in base.items() if k in ('gmo10_fixed_dev','gmo15_fixed_dev','box200_fixed_dev','torque_gmo10_fixed_dev','gmo10_fixed_matched','gmo10_rolling_matched','gmo10_aci_observed_matched','gmo10_latch','gmo10_cusum')}
    trials={}
    for name,mode,permit in (
        ('unbounded_center','unbounded_center',None),('bounded_threshold','bounded_threshold',None),('bounded_center','bounded_center',None),('shared_budget','joint_budget',None),
        ('trusted_gate','joint_budget',reference_gate(points,seq,0.)),('faultaware_gate','joint_budget',reference_gate(points,seq,C['common_bias_bound_N']))):
        result=shadow(t,r,h0,settings['history'],mode,B,permit,seq)
        alarms[name]=result['alarms'];trials[name]=result
    alarms['parallel_fixed_or_shared']=alarms['gmo10_fixed_dev']|alarms['shared_budget']
    return alarms,trials,dict(h0=h0,budget=B)

def protection_score(trials,r,ext):
    norm=amplitude(ext);error=amplitude(r-ext);large=norm>=C['protected_disturbance_norm_min_Nm'];eligible=large&(error<=C['declared_total_error_Nm'])
    result={}
    for k,v in trials.items():
        guard=eligible if v['certifiable'] else np.zeros_like(eligible)
        misses=int(np.sum(~v['alarms']&guard));assert misses==0 if v['certifiable'] else True
        result[k]=dict(large_disturbance_samples=int(large.sum()),eligible_samples=int(guard.sum()),error_assumption_failed_large=int(np.sum(large&~eligible)),
                       eligible_misses=misses,all_large_misses=int(np.sum(large&~v['alarms'])),
                       observed_coverage=float(np.mean(~v['alarms'])),update_count=v['updates'],blocked_count=v['blocked'],resets=v['resets'],
                       max_spent_Nm=float(v['spent'].max()),wall_s=v['wall_s'],certifiable=v['certifiable'])
    return result
