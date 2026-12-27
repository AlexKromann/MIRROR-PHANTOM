"""Held-out causal observer comparison: common packets and frozen gain."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from time import perf_counter
import json,os
import numpy as np
from src.p5c_lab.integration import run,reference,compare,save_trace,Case,verify_protocol
from src.p5b_lab.model import parameters
from src.p5b_lab.acquisition import observe
OUT=Path("results/Phase-5C/benchmark")
K=15.;TH=.02

def estimate(points,blocks,damping):
    """Receives only causal points, nominal calibration, completed past blocks."""
    rows=[];history={};prev=None
    for p in points:
        k=p["sequence"];dt=p["t"]-prev["t"] if prev is not None else 0.
        contiguous=prev is not None and k==prev["sequence"]+1 and dt>0
        if not contiguous:history={}
        drag=.025*p["w"]+.025*p["fr"];motor=2*p["i"]-.006*p["aw"]-drag
        momentum=p["momentum"];common=p["grad"]-damping*p["v"]
        residuals={"current_proxy":p["nominal"]-2*p["i"],"motor_inverse":p["nominal"]-motor}
        inputs={"link_momentum":(momentum,motor+common),
                "combined_momentum":(momentum+.006*p["w"],2*p["i"]-drag+common)}
        if "torque" in p:inputs["independent_torque"]=(momentum,p["torque"]+common)
        for method,(mom,u) in inputs.items():
            if method in history:
                old_m,old_u,old_r=history[method]
                r=((1-K*dt/2)*old_r+K*(mom-old_m-dt*(u+old_u)/2))/(1+K*dt/2)
            else:r=np.zeros_like(mom)
            history[method]=(mom,u,r);residuals[method]=r
        rows.append(dict(sequence=k,acquisition_s=p["t"],processing_s=p["processing_s"],estimates={k:v.tolist() for k,v in residuals.items()}))
        prev=p
    return rows

def metrics(pred,ext,total,t,processing):
    e=np.max(abs(ext),axis=1)>TH;alarm=np.max(abs(pred),axis=1)>TH
    def fraction(x,y):return float(np.mean(x[y])) if np.any(y) else None
    first=np.flatnonzero(e);hits=np.flatnonzero(e&alarm)
    return dict(external_rmse_Nm=float(np.sqrt(np.mean((pred-ext)**2))),total_rmse_Nm=float(np.sqrt(np.mean((pred-total)**2))),
                detection=fraction(alarm,e),false_alarm=fraction(alarm,~e),first_detection_latency_s=float(processing[hits[0]]-t[first[0]]) if len(first) and len(hits) else None,
                samples=len(t),true_active=int(e.sum()),alerts=int(alarm.sum()))

def work(task):
    condition,c=task;tag=f"{c.seed}-{condition}";folder=OUT/tag;folder.mkdir(parents=True,exist_ok=True)
    z,info=run(c,1.5,.005,method="RK45",segmented=True);save_trace(folder/"plant.npz",z)
    # Individual independent numerical verification for each benchmark case.
    ref,ri=reference(c,1.5,.005,method="DOP853");check=compare(z,ref,info)
    save_trace(folder/"independent.npz",ref)
    nominal,_,_=parameters(c);points,blocks,packets,_=observe(nominal,z,c)
    t0=perf_counter();rows=estimate(points,blocks,np.array(nominal.damping));elapsed=perf_counter()-t0
    scores={};series={}
    for name in ("current_proxy","motor_inverse","link_momentum","combined_momentum","independent_torque"):
        records=[r for r in rows if name in r["estimates"]]
        if not records:continue
        ix=np.array([r["sequence"] for r in records]);pred=np.array([r["estimates"][name] for r in records]);ext=z["external"][ix]
        eff=np.array([nominal.inverse(z["q"][j],z["v"][j],z["a"][j])-z["delivered"][j] for j in ix])
        scores[name]=metrics(pred,ext,eff,z["t"][ix],np.array([r["processing_s"] for r in records]))
        series[name]=dict(t=z["t"][ix].tolist(),estimate=pred.tolist(),external=ext.tolist(),effective=eff.tolist())
    if blocks:
        ix=np.array([b["sequence"] for b in blocks]);pred=np.array([b["b"]-b["motor_balance"] for b in blocks])
        ext=np.array([np.mean(z["external"][max(0,a-12):a+1],axis=0) for a in ix])
        # Score against causal block-average truth with exact matching start/end.
        ext=[];eff=[]
        for b in blocks:
            ids=np.flatnonzero((z["t"]>=b["start"]-1e-5)&(z["t"]<=b["t"]+1e-5))
            ts=z["t"][ids]
            ext.append(np.trapezoid(z["external"][ids],x=ts,axis=0)/(ts[-1]-ts[0]))
            e=np.array([nominal.inverse(z["q"][j],z["v"][j],z["a"][j])-z["delivered"][j] for j in ids])
            eff.append(np.trapezoid(e,x=ts,axis=0)/(ts[-1]-ts[0]))
        scores["p5b_block_momentum"]=metrics(pred,np.array(ext),np.array(eff),z["t"][ix],np.array([r["processing_s"] for r in blocks]))
        series["p5b_block_momentum"]=dict(t=z["t"][ix].tolist(),estimate=pred.tolist(),external=np.array(ext).tolist(),effective=np.array(eff).tolist())
    r=dict(tag=tag,condition=condition,case=asdict(c),verification=check,reference_info=ri,plant_info={k:v for k,v in info.items() if k not in ("segments","events")},
           causal_packet_reasons=packets["reasons"],causal_points=len(points),completed_blocks=len(blocks),observer_wall_s=elapsed,scores=scores)
    (folder/"summary.json").write_text(json.dumps(r,indent=2));(folder/"series.json").write_text(json.dumps(series));(folder/"public-packets.json").write_text(json.dumps(packets))
    return r
def main():
    verify_protocol()
    for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
    cases=[]
    for seed in (6321,6322):
        n=2 if seed==6321 else 3
        for name,kw in [
            ("quiet",dict(payload=0,force_x=0,force_y=0)),
            ("nominal_external",dict(payload=0,force_x=.15,force_y=-.25,force_mode="variable")),
            ("combined",dict(payload=.08,force_x=.15,force_y=-.25,force_mode="variable")),
            ("drive_shift",dict(payload=0,force_x=0,force_y=0,gain=1.8,drive_scale=1.4,stiffness=65)),
            ("common_reference_fault",dict(payload=.08,force_x=.15,force_y=-.25,force_mode="variable",fault="common"))]:
            cases.append((name,Case(n=n,seed=seed,geometry=1.07 if n==3 else .92,**kw)))
    # Run one predeclared development seed before heldout and preserve it.
    dev=work(("development",Case(n=2,seed=6311,payload=0,force_x=.12,force_y=-.22)))
    print(dev["tag"],dev["verification"]["pass_gate"],flush=True)
    with ProcessPoolExecutor(max_workers=4) as ex:
        results=[]
        for r in ex.map(work,cases):
            results.append(r);print(r["tag"],r["verification"]["pass_gate"],flush=True)
    (OUT.parent/"benchmark.json").write_text(json.dumps(dict(dev=dev,heldout=results),indent=2))
if __name__=="__main__":main()
