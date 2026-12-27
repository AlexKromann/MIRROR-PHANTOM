"""Adaptive observed-score calibration. Feedback availability is part of the model."""
import json
from collections import deque
import numpy as np
from src.p5e_lab.protocol import P,OUT,verify
C=P['aci']

def threshold(hist,alpha):
    if alpha<=0:return np.inf
    if alpha>=1:return -np.inf
    # Finite sample conformal order statistic (infinite when order exceeds history).
    values=np.sort(np.asarray(hist));k=int(np.ceil((len(values)+1)*(1-alpha)))
    return float(values[min(k-1,len(values)-1)]) if k<=len(values) else np.inf

def calibrate(dev,heldout,mode,delay=0):
    hist=deque(np.asarray(dev).tolist(),maxlen=C['history']);alpha=C['target_alpha'];orig=alpha
    fixed=threshold(hist,alpha);queue=deque();thresholds=[];errors=[];alpha_trace=[];feedback=[]
    count=0;feedback_errors=0
    def process(t):
        nonlocal alpha,count,feedback_errors
        while queue and queue[0][0]<=t:
            _,s,e=queue.popleft();hist.append(float(s));feedback_errors+=int(e);count+=1
            if mode.startswith('aci'):
                alpha+=C['gamma']*(C['target_alpha']-int(e))
                if mode=='aci_clipped':alpha=float(np.clip(alpha,.001,.999))
    for k,s in enumerate(heldout):
        process(k)
        q=fixed if mode in ('fixed','aci_unavailable') else threshold(hist,alpha if mode.startswith('aci') else C['target_alpha'])
        # Score is observed only after threshold issued.
        e=bool(s>q);thresholds.append(q);errors.append(e);alpha_trace.append(alpha)
        if mode!='aci_unavailable':
            queue.append((k+delay,float(s),e));process(k)
        feedback.append(count)
    return dict(threshold=np.array(thresholds),errors=np.array(errors),alpha=np.array(alpha_trace),feedback=np.array(feedback),alpha_initial=orig,alpha_final=alpha,
                feedback_count=count,feedback_errors=feedback_errors,pending=len(queue))

def pack(x,truth=None,regimes=None):
    alert=x['errors'];result=dict(coverage=float(1-np.mean(alert)),alerts=int(alert.sum()),feedback_count=x['feedback_count'],pending=x['pending'],
        alpha_final=float(x['alpha_final']),full_sets=int(np.isposinf(x['threshold']).sum()),empty_sets=int(np.isneginf(x['threshold']).sum()),
        telescoping_error=float(abs(x['alpha_final']-x['alpha_initial']-C['gamma']*(C['target_alpha']*x['feedback_count']-x['feedback_errors']))))
    if truth is not None:
        truth=np.asarray(truth,dtype=bool);result.update(detection=float(np.mean(alert[truth])) if truth.any() else None,false_alert=float(np.mean(alert[~truth])) if (~truth).any() else None)
    if regimes is not None:result['regime_coverage']={name:float(1-np.mean(alert[np.asarray(regimes)==name])) for name in sorted(set(regimes))}
    result['threshold']=[float(q) if np.isfinite(q) else None for q in x['threshold']]
    result['threshold_kind']=['full' if np.isposinf(q) else 'empty' if np.isneginf(q) else 'finite' for q in x['threshold']]
    result['error']=alert.tolist();result['alpha']=x['alpha'].tolist()
    return result
def run():
    verify();rows=[]
    for seed in (6502,6503):
        rng=np.random.default_rng(seed);dev=abs(rng.normal(0,1,100));N=C['synthetic_length']
        signal=rng.normal(0,1,N);regime=np.array(['nominal']*N,dtype=object);regime[200:500]='common_bias';signal[200:500]+=np.linspace(0,4,300)
        regime[500:700]='burst';signal[500:700]+=rng.uniform(0,1,200)<.1;signal[500:700]+=(rng.uniform(0,1,200)<.1)*6
        regime[700:]='persistent_external';signal[700:]+=4;truth=regime=='persistent_external';scores=abs(signal)
        tests={}
        for mode in ['fixed','rolling','aci_observed','aci_clipped','aci_delayed','aci_unavailable']:
            x=calibrate(dev,scores,mode,C['feedback_delay'] if mode=='aci_delayed' else 0)
            tests[mode]=pack(x,truth,regime.tolist())
        rows.append(dict(seed=seed,scores=scores.tolist(),regimes=regime.tolist(),truth_external=truth.tolist(),methods=tests))
    (OUT/'aci-synthetic.json').write_text(json.dumps(rows,indent=2))
    for r in rows:print(r['seed'],[(k,round(v['coverage'],3),round(v['detection'],3),round(v['false_alert'],3),v['full_sets']) for k,v in r['methods'].items()])
if __name__=='__main__':run()
