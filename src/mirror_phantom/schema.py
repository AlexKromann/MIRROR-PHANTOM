"""Version 1.0 private simulation-only browser interchange. Strict finite JSON and availability semantics."""
import hashlib,json,math,re
from dataclasses import asdict
from . import __version__
from .packets import Config
from .reference import ReferenceContract

SCHEMA="mirror-phantom-laboratory/1.0"
METHODS=("gmo10","gmo15","box200","torque_gmo10")
UNITS={"time":"ns","position":"rad","torque":"N m","length":"m","mass":"kg"}
MAX_BYTES=8_000_000
MAX_ROWS=10_001
MAX_TIME=2**53-1
HEX=re.compile(r"^[0-9a-f]{64}$")
ID=re.compile(r"^[a-zA-Z0-9_-]{1,80}$")

def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def finite(x):
    return type(x) in (int,float) and -1e12<=x<=1e12 and math.isfinite(x)
def ns(x,signed=False):
    return type(x) is int and (-MAX_TIME if signed else 0)<=x<=MAX_TIME
def vec(v,n):return isinstance(v,list) and len(v)==n and all(finite(x) for x in v)
def check(ok,msg):
    if not ok:raise ValueError(msg)

def metrics(records,truth=None):
    m=dict(total=len(records),admitted=sum(r["admission"]=="ready" for r in records),
           observers={k:dict(ready=sum(r["observers"][k]["status"]=="ready" for r in records),alarms=sum(r["observers"][k]["alarm"] is True for r in records)) for k in METHODS},
           reference_available=sum(r["reference"]["state"]=="available_conditional" for r in records),
           reference_abstain=sum(r["reference"]["attribution"]=="abstain" for r in records),
           operational_certified=sum(r["reference"]["premise"]=="certain_conditional" for r in records))
    if truth is not None:
        rows={r["sequence"]:r for r in records};n=0;eligible=0
        for t in truth:
            r=rows[t["sequence"]]["observers"]["gmo10"]["residual_Nm"]
            if r is None:continue
            d=t["external_torque_Nm"];n+=1
            eligible+=max(abs(x) for x in d)>=.06 and max(abs(x-y) for x,y in zip(r,d))<=.015
        m["truth_scored"]=n;m["truth_eligible"]=eligible
    return m

def make_scenario(identifier,kind,stream,records,source_sha,truth=None,shadow=None):
    # Only explicitly listed simulation and observer fields leave the research runtime.
    rows=[]
    for r in records:
        row={k:r.get(k) for k in ("sequence","processing_ns","acquisition_ns","acquisition_uncertainty_ns","host_age_ns","joint_position_rad","admission","adaptation","observers","reference")}
        rows.append(row)
    model=stream.model
    return dict(id=identifier,source_kind=kind,source_sha256=source_sha,model=dict(joints=model.n,lengths_m=list(model.lengths)),
                config=asdict(stream.config),reference_contract=asdict(stream.contract),
                records=rows,evaluation_truth=truth,metrics=metrics(rows,truth),shadow=shadow,adaptation="HOLD")
def document(protocol_sha,scenarios):
    d=dict(schema_version=SCHEMA,software_version=__version__,protocol_sha256=protocol_sha,units=UNITS,scenarios=scenarios,adaptation="HOLD")
    validate(d);return d

def _finite_tree(x):
    if isinstance(x,dict):return all(isinstance(k,str) and _finite_tree(v) for k,v in x.items())
    if isinstance(x,list):return all(_finite_tree(v) for v in x)
    return x is None or isinstance(x,(str,bool)) or ns(x,True) or finite(x)

def validate(d):
    check(isinstance(d,dict) and d.get("schema_version")==SCHEMA and d.get("software_version")==__version__ and d.get("units")==UNITS and d.get("adaptation")=="HOLD","schema, units or mode mismatch")
    check(isinstance(d.get("protocol_sha256"),str) and HEX.fullmatch(d["protocol_sha256"]),"protocol digest")
    scenarios=d.get("scenarios");check(isinstance(scenarios,list) and 1<=len(scenarios)<=12,"scenario count");seen=set()
    for s in scenarios:
        check(isinstance(s,dict) and isinstance(s.get("id"),str) and ID.fullmatch(s["id"]) and s["id"] not in seen and s.get("source_kind") in ("synthetic_measurement","prerecorded_simulation") and s.get("adaptation")=="HOLD","scenario identity/source")
        seen.add(s["id"]);check(isinstance(s.get("source_sha256"),str) and HEX.fullmatch(s["source_sha256"]),"source digest")
        check(s.get("config")==asdict(Config()) and s.get("reference_contract")==asdict(ReferenceContract()),"v1 requires frozen timing and reference contracts")
        model=s.get("model");check(isinstance(model,dict) and type(model.get("joints")) is int and 1<=model["joints"]<=4,"joint model");n=model["joints"]
        check(vec(model.get("lengths_m"),n) and min(model["lengths_m"])>0,"geometry")
        rows=s.get("records");check(isinstance(rows,list) and 1<=len(rows)<=MAX_ROWS,"record count");last=-1
        for j,r in enumerate(rows):
            check(isinstance(r,dict) and type(r.get("sequence")) is int and r["sequence"]==j and ns(r.get("processing_ns")) and r["processing_ns"]>last and r.get("adaptation")=="HOLD","order/mode")
            last=r["processing_ns"];admitted=r.get("admission")=="ready";acq=r.get("acquisition_ns")
            if admitted:
                check(ns(acq,True) and acq<=last and ns(r.get("acquisition_uncertainty_ns")) and r.get("host_age_ns")==last-acq and vec(r.get("joint_position_rad"),n),"admitted timestamp/position")
            else:
                check(r.get("admission") in ("missing_or_invalid","required_skew") and all(r.get(k) is None for k in ("acquisition_ns","acquisition_uncertainty_ns","host_age_ns","joint_position_rad")),"unavailable timestamp")
            o=r.get("observers");check(isinstance(o,dict) and set(o)==set(METHODS),"observer names")
            for k,v in o.items():
                check(isinstance(v,dict) and v.get("status") in ("ready","warmup","unavailable"),"observer state")
                if v["status"]=="ready":
                    check(admitted and vec(v.get("residual_Nm"),n) and type(v.get("alarm")) is bool and v["alarm"]==(max(abs(x) for x in v["residual_Nm"])>.02),"ready observer")
                else:check(v.get("residual_Nm") is None and v.get("alarm") is None,"unavailable observer must be null")
            ref=r.get("reference")
            check(isinstance(ref,dict) and ref.get("state") in ("unavailable","inconsistent","numerical_failure","available_conditional") and ref.get("attribution") in ("abstain","external_required","below_threshold") and ref.get("premise") in ("unavailable","certain_conditional","possible_in_outer_box","excluded_by_outer_box"),"reference state")
            box=ref.get("torque_interval_Nm")
            if ref["state"]=="available_conditional":
                check(admitted and isinstance(box,list) and len(box)==n and all(vec(v,2) and v[0]<=v[1] for v in box),"reference interval")
                check(vec(ref.get("amplitude_bounds_Nm"),2) and 0<=ref["amplitude_bounds_Nm"][0]<=ref["amplitude_bounds_Nm"][1],"amplitude interval")
                check(ref.get("error_upper_Nm") is None or finite(ref["error_upper_Nm"]) and ref["error_upper_Nm"]>=0,"reference error")
                check(ref.get("budget_lower_Nm") is None or finite(ref["budget_lower_Nm"]),"reference budget")
                if o["gmo10"]["status"]!="ready":
                    check(ref["premise"]=="unavailable" and ref.get("error_upper_Nm") is None and ref.get("budget_lower_Nm") is None,"premise without residual")
                if ref["premise"]=="certain_conditional":
                    check(o["gmo10"]["status"]=="ready" and ref["amplitude_bounds_Nm"][0]>=.06 and ref["error_upper_Nm"] is not None and ref["error_upper_Nm"]<=.015,"invalid certain premise")
            else:check(box is None and ref["attribution"]=="abstain" and ref["premise"]=="unavailable","unavailable reference")
        truth=s.get("evaluation_truth")
        if truth is not None:
            check(s["source_kind"]=="prerecorded_simulation" and isinstance(truth,list) and len(truth)<=len(rows),"truth scope")
            prev=-1
            for t in truth:
                check(isinstance(t,dict) and type(t.get("sequence")) is int and prev<t["sequence"]<len(rows) and vec(t.get("external_torque_Nm"),n),"truth sequence")
                prev=t["sequence"]
        check(s.get("metrics")==metrics(rows,truth),"metrics inconsistent with records")
        shadow=s.get("shadow")
        check(shadow is None or isinstance(shadow,dict) and shadow.get("adaptation")=="HOLD","shadow mode")
    check(_finite_tree(d),"nonfinite or oversized numeric value")
    check(len(json.dumps(d,allow_nan=False).encode())<=MAX_BYTES,"document size")
    return d

def loads(raw):
    check(isinstance(raw,(str,bytes)) and len(raw.encode() if isinstance(raw,str) else raw)<=MAX_BYTES,"document size")
    def bad(value):raise ValueError("nonfinite JSON: "+value)
    return validate(json.loads(raw,parse_constant=bad))
