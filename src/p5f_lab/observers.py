"""Causal lumped disturbance estimators and fixed-baseline evidence detectors."""
from time import perf_counter
from collections import deque
import numpy as np
from src.p5f_lab.protocol import P
from src.p5d_lab.observers import signal
from src.p5e_lab.aci import calibrate
O=P['observer']

def gmo(t,p,u,gain,seq):
    r=np.zeros_like(p)
    for k in range(1,len(t)):
        dt=t[k]-t[k-1]
        if dt<=0 or seq[k]!=seq[k-1]+1:continue
        b=gain*dt/2;r[k]=((1-b)*r[k-1]+gain*(p[k]-p[k-1]-dt*(u[k]+u[k-1])/2))/(1+b)
    return r

def box(t,p,u,seq,window,robust=False):
    r=np.full_like(p,np.nan);integral=np.zeros_like(p);start=0
    length=round(window/.005);sub=round(O['robust_subwindow_s']/.005)
    for k in range(1,len(t)):
        if seq[k]!=seq[k-1]+1 or t[k]<=t[k-1]:
            start=k;continue
        dt=t[k]-t[k-1];integral[k]=integral[k-1]+dt*(u[k]+u[k-1])/2
        j=k-length
        if j<start:continue
        if not robust:r[k]=(p[k]-p[j]-integral[k]+integral[j])/(t[k]-t[j])
        else:
            edges=list(range(j,k,sub))+[k]
            differences=[(p[b]-p[a]-integral[b]+integral[a])/(t[b]-t[a]) for a,b in zip(edges[:-1],edges[1:])]
            r[k]=np.median(differences,axis=0)
    return r

def point_estimates(points,arm):
    t=np.array([p['t'] for p in points]);seq=np.array([p['sequence'] for p in points])
    data=[signal(p,np.asarray(arm.damping),'motor') for p in points]
    mom,u=map(np.array,zip(*data));out={};elapsed={}
    for name,fn in [('gmo10',lambda:gmo(t,mom,u,10,seq)),('gmo15',lambda:gmo(t,mom,u,15,seq)),
                    ('box100',lambda:box(t,mom,u,seq,.1)),('box200',lambda:box(t,mom,u,seq,.2)),
                    ('robust_box200',lambda:box(t,mom,u,seq,.2,True))]:
        start=perf_counter();out[name]=fn();elapsed[name]=perf_counter()-start
    # Separate independent measured transmitted torque tier, only on actual admitted channel.
    if all('torque' in p for p in points):
        d=[signal(p,np.asarray(arm.damping),'torque') for p in points];m,v=map(np.array,zip(*d))
        start=perf_counter();out['torque_gmo10']=gmo(t,m,v,10,seq);elapsed['torque_gmo10']=perf_counter()-start
    keep=np.logical_and.reduce([np.all(np.isfinite(v),axis=1) for v in out.values()])
    return dict(t=t[keep],seq=seq[keep],processing=np.array([p['processing_s'] for p in points])[keep],residuals={k:v[keep] for k,v in out.items()},availability=float(np.mean(keep)),timing=elapsed)

def amplitude(r):return np.max(abs(r),axis=1)

def latch(t,score,threshold,seq=None):
    alarms=np.zeros(len(t),bool);state=False;above=0.;below=0.
    for k,s in enumerate(score):
        dt=t[k]-t[k-1] if k else 0.
        if k and (dt<=0 or (seq is not None and seq[k]!=seq[k-1]+1)):
            state=False;above=below=0.;continue
        above=above+dt if s>threshold else 0.
        below=below+dt if s<O['latch_release_ratio']*threshold else 0.
        if not state and above>=O['latch_confirm_s']:state=True
        if state and below>=O['latch_release_s']:state=False
        alarms[k]=state
    return alarms

def cusum(t,r,mu,scale,kappa,h,threshold,seq=None):
    alarms=np.zeros(len(t),bool);sp=np.zeros(r.shape[1]);sm=np.zeros_like(sp);state=False;below=0.
    for k,rr in enumerate(r):
        dt=t[k]-t[k-1] if k else 0.
        if k and (dt<=0 or (seq is not None and seq[k]!=seq[k-1]+1)):
            sp*=0;sm*=0;state=False;below=0.;continue
        z=(rr-mu)/scale;sp=np.maximum(0.,sp+z-kappa);sm=np.maximum(0.,sm-z-kappa)
        below=below+dt if np.max(abs(rr))<O['latch_release_ratio']*threshold else 0.
        if max(sp.max(),sm.max())>h:state=True
        if below>=O['latch_release_s']:
            sp*=0;sm*=0;state=False
        alarms[k]=state
    return alarms

def freeze(quiet,dev):
    thresholds={k:max(O['fixed_floor_Nm'],float(np.quantile(amplitude(v),O['dev_calibration_quantile']))) for k,v in quiet['residuals'].items()}
    r=quiet['residuals']['gmo10'];mu=np.median(r);scale=np.maximum(.003,1.4826*np.median(abs(r-mu)))
    grid=[]
    for kappa in O['cusum_kappa_grid']:
        for h in O['cusum_h_grid']:
            q=cusum(quiet['t'],r,mu,scale,kappa,h,thresholds['gmo10'],quiet['seq'])
            losses=[]
            for d,active in dev:
                a=cusum(d['t'],d['residuals']['gmo10'],mu,scale,kappa,h,thresholds['gmo10'],d['seq'])
                if active.any():losses.append(float(np.mean(~a[active])))
            value=float(np.mean(q))+float(np.mean(losses))
            grid.append(dict(kappa=kappa,h=h,quiet_alert=float(np.mean(q)),missed_active=float(np.mean(losses)),loss=value))
    best=min(grid,key=lambda r:r['loss'])
    return dict(thresholds=thresholds,nominal_mu=mu.tolist(),nominal_scale=scale.tolist(),cusum_selected=best,grid=grid,history=amplitude(r)[-100:].tolist())

def detector_bank(d,settings):
    t=d['t'];seq=d['seq'];r=d['residuals'];th=settings['thresholds'];score=amplitude(r['gmo10'])
    result={k+'_fixed_dev':amplitude(v)>th[k] for k,v in r.items()}
    result['gmo10_fixed_floor']=score>O['fixed_floor_Nm']
    for method in ('fixed','rolling','aci_observed','aci_unavailable'):
        # Exact matched initial history/order statistic for every adaptive comparison.
        a=calibrate(settings['history'],score,method)
        result['gmo10_'+method+'_matched']=a['errors']
    result['gmo10_latch']=latch(t,score,th['gmo10'],seq)
    a=settings['cusum_selected'];result['gmo10_cusum']=cusum(t,r['gmo10'],np.asarray(settings['nominal_mu']),np.asarray(settings['nominal_scale']),a['kappa'],a['h'],th['gmo10'],seq)
    return result

def evaluate(alarms,ext,eff,t,proc,condition):
    a=np.asarray(alarms,bool);e=amplitude(ext)>O['activity_threshold_Nm'];m=amplitude(eff)>O['activity_threshold_Nm']
    def frac(mask,value):return float(np.mean(value[mask])) if mask.any() else None
    first=np.flatnonzero(e);hits=np.flatnonzero(e&a);tail=e&(t>=1.8)
    release=None;censored=False
    if condition=='pulse' and first.size:
        last=first[-1]
        for k in range(last+1,len(t)):
            end=np.searchsorted(t,t[k]+O['latch_release_s'],side='right')
            if end<=len(t) and t[-1]>=t[k]+O['latch_release_s'] and not a[k:end].any():
                release=float(proc[k]-t[last]);break
        censored=release is None
    return dict(detection=frac(e,a),effective_warning=frac(m,a),inactive_alert=frac(~e,a),active_samples=int(e.sum()),inactive_samples=int((~e).sum()),
                sustained_detection=frac(tail,a) if condition in ('persistent','weak','ramp','combined','common_combined') else None,
                sustained_active=int(tail.sum()) if condition in ('persistent','weak','ramp','combined','common_combined') else 0,
                onset_s=float(proc[hits[0]]-t[first[0]]) if len(first) and len(hits) else None,
                pre_onset_alert=frac(t<t[first[0]],a) if len(first) else None,pulse_release_s=release,pulse_release_censored=censored,
                observed_score_coverage=float(np.mean(~a)))

