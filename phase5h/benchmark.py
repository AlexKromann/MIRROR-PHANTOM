"""Fresh frozen benchmark. Public observation is formed before scoring truth is opened."""
from dataclasses import replace,asdict
from time import perf_counter,sleep
import json,traceback
import numpy as np
from src.p5h_lab.protocol import P,OUT,verify
from src.p5b_lab.model import Case,parameters
from src.p5b_lab.acquisition import packets_from,receive,block_rows
from src.p5f_lab.observers import point_estimates,freeze,evaluate,amplitude
from src.p5g_lab.detectors import bank
from src.p5g_lab.adaptation import proposals,score_proposals
from src.p5h_lab.detectors import evaluate_reference,score_reference
from phase5h.plant import tasks

def read(f):return json.loads(f.read_text())
def serial(x):
    if isinstance(x,np.ndarray):
        if np.issubdtype(x.dtype,np.floating):return [serial(v) for v in x] if x.ndim else serial(float(x))
        return x.tolist()
    if isinstance(x,(float,np.floating)):return float(x) if np.isfinite(x) else None
    if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
    if isinstance(x,list):return [serial(v) for v in x]
    if isinstance(x,np.integer):return int(x)
    if isinstance(x,np.bool_):return bool(x)
    return x

def public(row):
    c=Case(**row['case']);nom,_,_=parameters(c);z=dict(np.load(OUT/'plant'/row['tag']/'plant.npz'))
    packets,maps,_=packets_from(z,c)
    if row['condition']=='drift_quiet':
        # Shared calibration change in sensor producer only; no label passed to estimator.
        def corrupted(p):
            if p.channel not in ('force','witness'):return p
            x=np.clip((p.sequence*.005-.5)/.6,0.,1.)
            return replace(p,values=tuple(np.array(p.values)+x*np.array([.18,-.07])))
        packets=[corrupted(p) for p in packets]
    frames,decisions=receive(packets,maps,c.n,len(z['t']));points,blocks=block_rows(nom,frames);d=point_estimates(points,nom)
    pub=dict(messages=[asdict(p) for p in packets],clock_maps={k:asdict(v) for k,v in maps.items()},decisions=decisions)
    return c,nom,z,points,blocks,d,pub
def labels(d,z,nom):
    ix=d['seq'];ext=z['external'][ix];eff=np.array([nom.inverse(z['q'][k],z['v'][k],z['a'][k])-z['delivered'][k] for k in ix])
    return ext,eff
def evaluate_case(r,settings):
    c,nom,z,points,blocks,d,pub=public(r);base,shadows,design=bank(d,settings,points)
    candidate=evaluate_reference(points,nom,d,settings,shadows['shared_budget']);alarms={k:v for k,v in base.items() if k in ('gmo10_fixed_dev','gmo15_fixed_dev','box200_fixed_dev','torque_gmo10_fixed_dev','gmo10_fixed_matched','gmo10_aci_observed_matched','shared_budget','gmo10_cusum','gmo10_latch','parallel_fixed_or_shared')}
    alarms.update(candidate['alarms'])
    start=perf_counter();a=proposals(blocks,points,c.n);adapt_s=perf_counter()-start
    # Only the scorer opens truth after causal decisions and prefix-only proposals.
    ext,eff=labels(d,z,nom);sc=score_reference(candidate,ext,d['residuals']['gmo10']);a=score_proposals(a,blocks,points,c.n,c.payload,z)
    condition=r['condition'];metric_condition='persistent' if condition in ('preload','rotating') else condition
    metrics={k:evaluate(v,ext,eff,d['t'],d['processing'],metric_condition) for k,v in alarms.items()}
    eligible=(amplitude(ext)>=P['detection']['Dmin_Nm'])&(amplitude(d['residuals']['gmo10']-ext)<=P['detection']['E_Nm'])
    baseline_eligible_misses={k:int((eligible&~v).sum()) for k,v in alarms.items()}
    change=candidate['change'];first=candidate['initial_reference_seq'];delta_true=np.array([nom.tip_jac(z['q'][k]).T@(z['force'][k]-z['force'][first]) for k in d['seq']]) if first is not None else np.zeros_like(ext)
    change_covered=change['valid']&np.all((delta_true>=change['lo']-1e-9)&(delta_true<=change['hi']+1e-9),axis=1);change_act=amplitude(delta_true)>P['detection']['activity_Nm']
    change_sc=dict(valid=int(change['valid'].sum()),contained=int(change_covered.sum()),positive=int(change['positive'].sum()),false_positive=int((change['positive']&~change_act).sum()),change_active=int(change_act.sum()),active_hits=int((change_act&change['positive']).sum()))
    out=dict(tag=r['tag'],condition=condition,case=r['case'],qualified=True,verification=r['verification'],common_points=len(d['t']),availability=d['availability'],detectors=metrics,
             reference=sc,design=design,eligible=int(eligible.sum()),eligible_misses=baseline_eligible_misses,change=change_sc,anchor_interval_N=candidate['anchor_interval_N'],anchor_samples=candidate['anchor_samples'],anchor_inconsistent=candidate['anchor_inconsistent'],
             calibration_contract_deliberate_falsification=condition in ('preload','drift_quiet'),trusted_bias_contract_deliberate_falsification=condition in ('common_combined','drift_quiet','independent_fault'),
             max_actual_speed_rad_s=float(np.max(abs(z['v']))),max_sampled_force_slew_N_s=float(np.max(abs(np.diff(z['force'],axis=0)/np.diff(z['t'])[:,None]))),
             candidate_runtime_s=candidate['total_runtime_s'],gmo10_runtime_s=d['timing']['gmo10'],adaptation=a,proposal_runtime_s=adapt_s)
    series=dict(t=d['t'],seq=d['seq'],processing=d['processing'],external=ext,effective=eff,residual=d['residuals']['gmo10'],alarms=alarms,eligible=eligible,
                q=z['q'][d['seq']],force=z['force'][d['seq']],change_true=delta_true,reference={k:{n:v for n,v in y.items() if n!='runtime_s'} for k,y in candidate['tiers'].items()},
                change=change,phase5g_shadow={k:shadows['shared_budget'][k] for k in ('center','threshold','spent')})
    folder=OUT/'benchmark'/r['tag'];folder.mkdir(parents=True,exist_ok=True)
    for name,data in [('summary',out),('series',series),('public-packets',pub)]:(folder/(name+'.json')).write_text(json.dumps(serial(data),allow_nan=False))
    return serial(out)
def main():
    verify();alltasks=tasks();dev=[];quiet=None
    for s,n,name,b in alltasks:
        if not b:continue
        f=OUT/'plant'/f'{s}-{name}'/'summary.json'
        while not f.exists():sleep(2)
        row=read(f);assert row['verification']['pass_gate'],row;_,nom,z,_,_,d,_=public(row)
        if name=='quiet':quiet=d
        else:dev.append((d,amplitude(labels(d,z,nom)[0])>.02))
    settings=freeze(quiet,dev);(OUT/'development-tuning.json').write_text(json.dumps(settings,indent=2));print('Frozen dev',settings['thresholds'],flush=True)
    expected=[f'{s}-{name}' for s,n,name,b in alltasks if not b];results={}
    while len(results)<len(expected):
        found=False
        for tag in expected:
            f=OUT/'plant'/tag/'summary.json'
            if tag in results or not f.exists():continue
            try:row=read(f)
            except json.JSONDecodeError:continue
            found=True
            if not row['verification']['pass_gate']:results[tag]=dict(tag=tag,qualified=False,reason=row['verification']);continue
            try:
                r=evaluate_case(row,settings);results[tag]=r;print(tag,'qualified',r['reference']['common']['certain'],r['reference']['anchored']['certain'],r['reference']['anchored']['false_positive'],flush=True)
            except Exception as e:
                traceback.print_exc();results[tag]=dict(tag=tag,qualified=False,error=str(e));print(tag,'evaluation failed',str(e),flush=True)
            (OUT/'benchmark-partial.json').write_text(json.dumps(list(results.values()),indent=2))
        if not found:
            if (OUT/'plant-bank.json').exists() and len(results)<len(expected):raise RuntimeError('missing plant records')
            sleep(2)
    (OUT/'benchmark.json').write_text(json.dumps([results[k] for k in expected],indent=2))
if __name__=='__main__':main()

