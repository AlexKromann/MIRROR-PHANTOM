"""Independent implementations of the published disturbance observer equations.

Prior PHANTOM uses the frozen Phase 5C observer on the same admitted packets.
Only scorer/tuner receives labels, and tuning uses historical development data.
"""
from time import perf_counter
import numpy as np
from src.p5d_lab.protocol import P
from phase5c.benchmark import metrics

def signal(p,damping,mode):
    drag=.025*p['w']+.025*p['fr']
    tm=2*p['i']-.006*p['aw']-drag
    common=p['grad']-damping*p['v']
    if mode=='combined':return p['momentum']+.006*p['w'],2*p['i']-drag+common
    if mode=='torque':
        if 'torque' not in p:return None
        return p['momentum'],p['torque']+common
    return p['momentum'],tm+common

def estimate(points,damping,method,gain,mode="motor"):
    """Causal point stream only. A missing sequence resets state without interpolation."""
    pred=[];indices=[];last=None;elapsed=0.
    for p in points:
        start=perf_counter();values=signal(p,damping,mode)
        if values is None:
            last=None;continue
        mom,u=values;dt=p['t']-last['t'] if last is not None else 0.
        reset=last is None or p['sequence']!=last['sequence']+1 or dt<=0
        if reset:
            r=np.zeros_like(mom);lp_m=mom.copy();lp_u=np.zeros_like(mom)
            hat=mom.copy();sigma=np.zeros_like(mom)
            x=np.column_stack((mom,np.zeros_like(mom)))
            cov=np.diag([P["observer"]["kalman_p_sigma"]**2,.04**2])
        elif method=="momentum":
            coef=gain*dt/2
            r=((1-coef)*r+gain*(mom-last_m-dt*(u+last_u)/2))/(1+coef)
        elif method=="filtered":
            coef=gain*dt/2;A=(1-coef)/(1+coef);B=coef/(1+coef)
            lp_m=A*lp_m+B*(mom+last_m);lp_u=A*lp_u+B*(u+last_u)
            r=gain*(mom-lp_m)-lp_u
        elif method=="kalman":
            A=np.array([[1.,dt],[0.,1.]])
            Q=gain*np.array([[dt**3/3,dt**2/2],[dt**2/2,dt]])
            x=x@A.T;x[:,0]+=dt*(u+last_u)/2
            cov=A@cov@A.T+Q
            R=P["observer"]["kalman_p_sigma"]**2;K=cov[:,0]/(cov[0,0]+R)
            x+=(mom-x[:,0])[:,None]*K
            J=np.eye(2)-np.outer(K,[1.,0.]);cov=J@cov@J.T+R*np.outer(K,K)
            r=x[:,1].copy()
        elif method=="sliding":
            T,S=gain
            e=hat-last_m;sign=np.tanh(e/.0002)
            hat=hat+dt*((u+last_u)/2-T*np.sqrt(abs(e))*sign+sigma)
            sigma=sigma-dt*S*sign;r=sigma.copy()
        else:raise ValueError(method)
        pred.append(r.copy());indices.append(p['sequence']);last=p;last_m=mom.copy();last_u=u.copy()
        elapsed+=perf_counter()-start
    return np.array(indices,dtype=int),np.array(pred),elapsed

def score(points,nominal,z,method,gain,mode="motor"):
    ix,pred,elapsed=estimate(points,np.asarray(nominal.damping),method,gain,mode)
    if not len(ix):return dict(samples=0,unavailable=True),None
    # Truth for scoring, after the estimates have been produced.
    ext=z['external'][ix]
    effective=np.array([nominal.inverse(z['q'][k],z['v'][k],z['a'][k])-z['delivered'][k] for k in ix])
    proc={p['sequence']:p['processing_s'] for p in points}
    metric=metrics(pred,ext,effective,z['t'][ix],np.array([proc[k] for k in ix]))
    metric['elapsed_s']=elapsed;metric['us_per_point']=elapsed/len(ix)*1e6
    trace=dict(t=z['t'][ix].tolist(),estimate=pred.tolist(),external=ext.tolist(),effective=effective.tolist(),sequence=ix.tolist())
    return metric,trace

def tune(dev_records):
    gains=P["observer"]["development_only_gains"]
    grid={"momentum":gains["momentum"],"filtered":gains["filtered_dynamics"],"kalman":gains["kalman_process_Nm2_per_s"],"sliding":gains["sliding_mode_pairs"]}
    results={};choices={}
    for method,options in grid.items():
        rows=[]
        for gain in options:
            scores=[score(points,nom,z,method,gain)[0] for points,nom,z in dev_records]
            rows.append(dict(gain=gain,mean_effective_RMSE=float(np.mean([s['total_rmse_Nm'] for s in scores])),individual=scores))
        chosen=min(rows,key=lambda x:x['mean_effective_RMSE'])
        results[method]=rows;choices[method]=chosen['gain']
    return dict(grid_scores=results,chosen=choices)
