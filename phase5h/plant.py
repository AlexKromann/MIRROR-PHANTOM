"""Fresh model family, identical historical gates; independent reference plant integration."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import os,json
import numpy as np
import phase5f.plant as old
from src.p5b_lab.model import Case
from src.p5c_lab.integration import compare,save_trace
from src.p5h_lab.protocol import P,OUT,verify

def profile(t,condition):
    if condition=='preload':return np.array([.18,-.19])
    if condition not in ('persistent','weak','pulse','combined','common_combined','rotating'):return np.zeros(2)
    f=np.array([.21,-.24]) if condition!='weak' else np.array([.065,-.065])
    x=np.clip((t-.48)/.14,0.,1.);env=.5-.5*np.cos(np.pi*x)
    if condition=='pulse':
        x=np.clip((t-1.35)/.14,0.,1.);env*=.5+.5*np.cos(np.pi*x)
    if condition=='rotating':f=.22*np.array([np.cos(22*t),np.sin(22*t)])
    return f*env

def case_for(seed,n,name):
    kw=dict(n=n,seed=seed,geometry=.87 if n==2 else 1.12,payload=.093 if name in ('payload','combined','common_combined') else 0.,
        stiffness=78. if n==2 else 91.,gap=.0045 if n==2 else .0075,preload=n==3,excitation=.96 if n==2 else 1.08,
        noise=1.3,force_x=0.,force_y=0.)
    if name=='common_combined':kw.update(fault='common')
    if name=='independent_fault':kw.update(fault='independent')
    if name=='combined':kw.update(gain=1.87,rotor_inertia=.0075,drive_scale=1.35)
    return Case(**kw)

def work(item):
    seed,n,name,dev=item;tag=f'{seed}-{name}';case=case_for(seed,n,name);dest=OUT/'plant'/tag;dest.mkdir(parents=True,exist_ok=True)
    # This worker alone supplies a new physical load schedule to the unchanged integrators.
    old.load_profile=profile
    try:
        z,i=old.solve(case,name);r,ri=old.solve(case,name,True);gate=compare(z,r,i)
        save_trace(dest/'plant.npz',z);save_trace(dest/'independent.npz',r)
        row=dict(tag=tag,condition=name,dev=dev,case=asdict(case),verification=gate,primary=i,reference=ri)
    except Exception as e:row=dict(tag=tag,condition=name,dev=dev,case=asdict(case),verification=dict(pass_gate=False,error=str(e)))
    (dest/'summary.json').write_text(json.dumps(row,indent=2));return row

def tasks():
    p=P['plant'];return [(*x,True) for x in p['development']]+[(s,n,c,False) for s,n in p['heldout_seeds'] for c in p['heldout_conditions']]+[(*x,False) for x in p['additional']]
def main():
    verify()
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(work,tasks()):
            rows.append(row);print(row['tag'],row['verification']['pass_gate'],flush=True)
    (OUT/'plant-bank.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':main()
