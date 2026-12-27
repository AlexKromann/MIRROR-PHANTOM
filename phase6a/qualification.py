"""Reproduce the immutable complete-channel bank, measure real compute wall time.
Scoring truth is loaded only after causal records have been generated.
"""
from time import perf_counter_ns
from pathlib import Path
import math,json,statistics
import numpy as np
from phase6a.common import ROOT,OUT,verify,read,write
from src.mirror_phantom.packets import Packet,Clock
from src.mirror_phantom.model import PlanarModel
from src.mirror_phantom.stream import Stream
from src.mirror_phantom.synthetic import scenario,packets
from src.p5b_lab.acquisition import Packet as OldPacket,receive as old_receive,block_rows
from src.p3_timing.packets import ClockCalibration
from src.p5f_lab.observers import point_estimates
from src.p5_lab.rigid import arm_for

def stats(ns):
    a=np.array(ns,float)/1e6
    return dict(count=len(a),median_ms=float(np.median(a)),p95_ms=float(np.quantile(a,.95)),p99_ms=float(np.quantile(a,.99)),max_ms=float(a.max()),
                mean_ms=float(a.mean()),over_5ms=int(np.sum(a>5)))

def replay(data,n,geometry,session):
    clocks={k:Clock(**v) for k,v in data["clock_maps"].items()};stream=Stream(session,PlanarModel.nominal(n,geometry),clocks)
    packets=[Packet(session=session,**x) for x in data["messages"]];pos=0;records=[];times=[];issue=None;shadow_ns=None
    for k in range(len(data["decisions"])):
        start=perf_counter_ns()
        while pos<len(packets) and packets[pos].arrival_ns<=stream.receiver.deadline_ns:
            stream.receive(packets[pos]);pos+=1
        records.append(stream.close());times.append(perf_counter_ns()-start)
        # Exact 1.5s prefix, separate research solver timing outside processing measurement.
        if k==300:
            start=perf_counter_ns();issue=stream.shadow();shadow_ns=perf_counter_ns()-start
    return stream,records,times,issue,shadow_ns

def case(folder):
    meta=read(folder/"summary.json");data=read(folder/"public-packets.json");n=meta["case"]["n"];geo=meta["case"]["geometry"]
    stream,records,elapsed,proposal,shadow_ns=replay(data,n,geo,folder.name)
    legacy_packets=[OldPacket(**x) for x in data["messages"]];maps={k:ClockCalibration(**v) for k,v in data["clock_maps"].items()}
    frames,decisions=old_receive(legacy_packets,maps,n,len(records));points,_=block_rows(arm_for(n,geo),frames);d=point_estimates(points,arm_for(n,geo))
    raw=read(folder/"series.json");methods={}
    for name in stream.observers:
        expected=d["residuals"][name]
        got=np.array([records[int(k)]["observers"][name]["residual_Nm"] for k in d["seq"]]);assert got.shape==expected.shape
        maxerr=float(np.max(abs(got-expected)));a=np.max(abs(got),axis=1)>.02;old=np.max(abs(expected),axis=1)>.02
        methods[name]=dict(common_samples=len(got),max_abs_error_Nm=maxerr,alarm_mismatch=int(np.sum(a!=old)),gate=bool(maxerr<=1e-9 and np.array_equal(a,old)))
    for a,b in zip(records,decisions):
        assert a["admission"]==b["reason"] and a["processing_ns"]==b["processing_ns"]
        if a["admission"]=="ready":assert a["acquisition_ns"]==b["acquisition_estimate_ns"]
    residual=np.array(raw["residual"]);ext=np.array(raw["external"]);common=list(map(int,d["seq"]))
    assert np.max(abs(residual-d["residuals"]["gmo10"]))<1e-12
    ref=[records[k]["reference"] for k in common];valid=np.array([x["state"]=="available_conditional" for x in ref])
    covered=0;false_positive=0;certain=0
    for x,true in zip(ref,ext):
        if x["state"]!="available_conditional":continue
        limits=np.array(x["torque_interval_Nm"]);covered+=bool(np.all((true>=limits[:,0])&(true<=limits[:,1])))
        false_positive+=int(x["attribution"]=="external_required" and max(abs(true))<=.02)
        certain+=x["premise"]=="certain_conditional"
    validation=stream.validate_shadow()
    result=dict(tag=folder.name,frames=len(records),common=len(common),methods=methods,compute=stats(elapsed),
                ages_ns=[min(x["host_age_ns"] for x in records if x["host_age_ns"] is not None),max(x["host_age_ns"] for x in records if x["host_age_ns"] is not None)],
                reference=dict(available=int(valid.sum()),covered=covered,false_positive=false_positive,certified_premise=certain),
                shadow_status=proposal["status"],shadow_validation=validation,shadow_compute_ms=shadow_ns/1e6,
                shadow_candidate_kg=proposal.get("conditional_candidate_kg"),capacities=stream.capacities())
    dest=OUT/"archive"/folder.name;dest.mkdir(parents=True,exist_ok=True)
    write("archive/"+folder.name+"/summary.json",result);write("archive/"+folder.name+"/shadow.json",proposal)
    return result,elapsed,records

def stress():
    stream,_=scenario(3);times=[]
    for k in range(10000):
        start=perf_counter_ns()
        for p in packets(k,3):stream.receive(p)
        x=stream.close();times.append(perf_counter_ns()-start)
        if x["observers"]["gmo10"]["status"]=="ready":
            assert all(math.isfinite(y) for y in x["observers"]["gmo10"]["residual_Nm"])
    assert stream.receiver.counters["ready"]==10000 and stream.peak_history==9 and stream.peak_window==41;return dict(compute=stats(times),capacities=stream.capacities(),total_frames=10000,all_decisions=stream.receiver.counters)

def main():
    verify();rows=[];elapsed=[]
    for folder in sorted((ROOT/"results/Phase-5H/benchmark").iterdir()):
        if not folder.is_dir():continue
        row,times,records=case(folder);rows.append(row);elapsed.extend(times);print(folder.name,all(x["gate"] for x in row["methods"].values()),row["shadow_status"],row["compute"]["p95_ms"],flush=True)
    result=dict(cases=len(rows),common_points=sum(x["common"] for x in rows),all_observer_comparison_pass=all(v["gate"] for x in rows for v in x["methods"].values()),
                archive_compute=stats(elapsed),max_observer_error_Nm=max(v["max_abs_error_Nm"] for x in rows for v in x["methods"].values()),shadow_ms=stats([round(x["shadow_compute_ms"]*1e6) for x in rows]),
                reference=dict(available=sum(x["reference"]["available"] for x in rows),covered=sum(x["reference"]["covered"] for x in rows),false_positive=sum(x["reference"]["false_positive"] for x in rows),certified_premise=sum(x["reference"]["certified_premise"] for x in rows)),
                rows=rows,stress=stress(),adaptation="HOLD")
    write("stream-qualification.json",result);print(result["archive_compute"],result["stress"],flush=True)
if __name__=="__main__":main()


