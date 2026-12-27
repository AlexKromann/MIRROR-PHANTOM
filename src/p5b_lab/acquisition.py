"""Public motor/link/current/voltage/temp/force messages and completed blocks.
Only simulated sensor producer touches the scorer trace.
"""
from dataclasses import dataclass,asdict
from collections import deque,Counter
import numpy as np
from src.p3_timing.packets import ClockCalibration,SECOND,divide_rounded
from src.p5b_lab.model import P
from src.p5_lab.drive import DriveParameters,mesh

S=P["sensor"]
REQUIRED=("q","s","i","V","T")
OPTIONAL=("force","witness","torque")
@dataclass(frozen=True)
class Packet:
    channel:str
    sequence:int
    calibration_id:str
    device_ns:int
    arrival_ns:int
    values:tuple

def packets_from(trace,c):
    rng=np.random.default_rng(c.seed+300000)
    channels=REQUIRED+OPTIONAL
    offsets=[17,-11,13,5,-7,9,-8,3]
    rates=[120,-91,-180,80,-65,160,47,-110]
    maps={ch:ClockCalibration(ch,"B-"+ch,0,offsets[j]*1000000,rates[j]*1000,10000,0) for j,ch in enumerate(channels)}
    messages=[];truth=[]
    pitch=2*np.pi/16384
    def noise(size,bound):return rng.uniform(-bound,bound,size)*c.noise
    for k,t in enumerate(trace["t"]):
        acq=round(float(t)*SECOND)
        q=np.round((trace["q"][k]+noise(c.n,.00010))/pitch)*pitch if c.noise else trace["q"][k].copy()
        s=np.round((trace["rotor"][k]+noise(c.n,.00010))/pitch)*pitch if c.noise else trace["rotor"][k].copy()
        i=trace["current"][k]+noise(c.n,.0007)
        V=trace["voltage"][k]+noise(c.n,.002)
        T=trace["temperature"][k]+noise(c.n,.075)
        F=trace["force"][k]+noise(2,.002);F2=trace["force"][k]+noise(2,.002)
        tau=trace["delivered"][k]+noise(c.n,.0015)
        # Explicit shared bias from start (constant LP nuisance); no hide through estimator.
        if c.fault in ("common","combined"):
            i=i+.015;V=V+.03;s=s+.0006;F=F+[.16,-.08];F2=F2+[.16,-.08]
        if c.fault=="independent":F=F+[.13,-.07]
        values=(q,s,i,V,T,F,F2,tau)
        for j,ch in enumerate(channels):
            if c.fault in ("drop","combined") and ch=="s" and k%61==27:continue
            clock=maps[ch]
            dev=clock.device_anchor_ns+divide_rounded(acq*(SECOND+clock.rate_ppb),SECOND)+int(rng.integers(-5000,5001))
            if c.fault=="clock" and ch=="s" and t>=1.5:dev+=800000
            arrival=acq+2_000_000+j*150000+int(rng.integers(0,1_000_001))
            messages.append(Packet(ch,k,clock.calibration_id,dev,arrival,tuple(map(float,values[j]))));truth.append((ch,k,acq))
    return sorted(messages,key=lambda m:m.arrival_ns),maps,truth

def receive(messages,maps,n,count):
    pos=0;pending={};frames=[];decisions=[]
    for k in range(count):
        cutoff=k*S["period_ns"]+S["cutoff_ns"]
        while pos<len(messages) and messages[pos].arrival_ns<=cutoff:
            p=messages[pos];pos+=1
            if p.sequence<k:continue
            slot=pending.setdefault(p.sequence,{})
            if p.channel not in slot:slot[p.channel]=p
            else:
                old=slot[p.channel]
                if old is None or (p.device_ns,p.calibration_id,p.values)!=(old.device_ns,old.calibration_id,old.values):slot[p.channel]=None
        slot=pending.pop(k,{})
        values={};times={};arrivals={}
        for ch in REQUIRED+OPTIONAL:
            if ch not in slot or slot[ch] is None or ch not in maps:continue
            p=slot[ch]
            if p.calibration_id!=maps[ch].calibration_id or len(p.values)!=(2 if ch in ("force","witness") else n) or not np.isfinite(p.values).all():continue
            t=maps[ch].estimate(p.device_ns)
            if t.latest>p.arrival_ns or t.latest>cutoff or cutoff-t.earliest>S["age_ns"]:continue
            values[ch]=np.array(p.values);times[ch]=t;arrivals[ch]=p.arrival_ns
        if any(ch not in values for ch in REQUIRED):
            frames.append(None);decisions.append(dict(sequence=k,processing_ns=cutoff,reason="missing_or_invalid"));continue
        e=times["q"]
        if any(abs(times[ch].center_ns-e.center_ns)+times[ch].uncertainty_ns+e.uncertainty_ns>S["max_skew_ns"] for ch in REQUIRED[1:]):
            frames.append(None);decisions.append(dict(sequence=k,processing_ns=cutoff,reason="required_skew"));continue
        for ch in OPTIONAL:
            if ch in values and abs(times[ch].center_ns-e.center_ns)+times[ch].uncertainty_ns+e.uncertainty_ns>S["max_skew_ns"]:values.pop(ch)
        frame=dict(sequence=k,t=e.center_ns/SECOND,processing_s=cutoff/SECOND,**values)
        frames.append(frame);decisions.append(dict(sequence=k,processing_ns=cutoff,reason="ready",acquisition_estimate_ns=e.center_ns,latest_required_arrival_ns=max(arrivals[ch] for ch in REQUIRED),optional_count=sum(ch in values for ch in OPTIONAL)))
    return frames,decisions

def block_rows(arm,frames):
    I=P["id"]; hist=deque(maxlen=I["derivative_samples"]);window=[];blocks=[];points=[];prev=None
    n=arm.n
    for f in frames:
        if f is None or (prev is not None and f["sequence"]!=prev+1):hist.clear();window.clear()
        if f is None:prev=None;continue
        prev=f["sequence"];hist.append(f)
        if len(hist)<hist.maxlen:continue
        t=(np.array([r["t"] for r in hist])-f["t"])/I["sample_s"]
        A=np.column_stack((np.ones(len(t)),t,t*t))
        q,v,a=np.linalg.lstsq(A,np.array([r["q"] for r in hist]),rcond=None)[0]
        s,w,aw=np.linalg.lstsq(A,np.array([r["s"] for r in hist]),rcond=None)[0]
        v/=I["sample_s"];w/=I["sample_s"];a*=2/I["sample_s"]**2;aw*=2/I["sample_s"]**2
        M,b,grad,_=arm.terms(q,v);mp,mg,B=arm.payload_momentum(q,v)
        rec=dict(f,ql=q,sl=s,v=v,w=w,a=a,aw=aw,momentum=M@v,grad=grad,mp=mp,mg=mg,B=B,fr=np.tanh(w/.05),Rfeature=f["i"]*(1+.0039*(f["T"]-25)),nominal=M@a+b)
        window.append(rec);points.append(rec)
        if len(window)<I["block_samples"]+1:continue
        ts=np.array([r["t"] for r in window]);duration=ts[-1]-ts[0]
        def avg(k):return np.trapezoid(np.array([r[k] for r in window]),x=ts,axis=0)/duration
        def delta(k):return (window[-1][k]-window[0][k])/duration
        def optional(k):return avg(k) if all(k in r for r in window) else None
        # b: link nominal balance, H: point-mass increment, B: mean tip Jacobian transpose.
        block=dict(sequence=f["sequence"],start=ts[0],t=ts[-1],processing_s=f["processing_s"],b=delta("momentum")-avg("grad")+np.array(arm.damping)*avg("v"),H=delta("mp")-avg("mg"),B=avg("B"),v=avg("v"),w=avg("w"),dw=delta("w"),fr=avg("fr"),i=avg("i"),di=delta("i"),V=avg("V"),Rfeature=avg("Rfeature"),delta=avg("sl")-avg("ql"),rate=avg("w")-avg("v"),delta_samples=np.array([r["sl"]-r["ql"] for r in window]),rate_samples=np.array([r["w"]-r["v"] for r in window]),force=optional("force"),witness=optional("witness"),torque=optional("torque"),reference_agrees=False,proxy=2*avg("i"),motor_balance=2*avg("i")-.006*delta("w")-.025*avg("w")-.025*avg("fr"))
        block["spring_nominal"]=np.trapezoid(np.array([mesh(r["sl"]-r["ql"],r["w"]-r["v"],DriveParameters())[0] for r in window]),x=ts,axis=0)/duration
        block["reference_agrees"]=block["force"] is not None and block["witness"] is not None and np.linalg.norm(block["force"]-block["witness"])<=.012
        # Conservative variation allowance for averaging B*F, component force slew.
        # For declared per-component slew S, |F(t)-Fbar| <= S*duration.
        bseries=np.array([r["B"] for r in window])
        block["force_variation_radius"]=I["force_slew_N_s"]*duration*np.max(np.sum(np.abs(bseries-block["B"]),axis=2),axis=0)
        blocks.append(block);window=[window[-1]]
    return points,blocks

def observe(arm,trace,c):
    messages,maps,truth=packets_from(trace,c)
    frames,decisions=receive(messages,maps,c.n,len(trace["t"]))
    points,blocks=block_rows(arm,frames)
    return points,blocks,dict(messages=[asdict(p) for p in messages],clock_maps={k:asdict(v) for k,v in maps.items()},decisions=decisions,reasons=dict(Counter(d["reason"] for d in decisions))),truth
