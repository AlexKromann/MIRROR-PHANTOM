/* Private offline research interface, version 1.0. Educational Number computations are not interval certificates. */
(function(root){
"use strict";
const METHODS=["gmo10","gmo15","box200","torque_gmo10"],UNITS={time:"ns",position:"rad",torque:"N m",length:"m",mass:"kg"};
const CONFIG={period_ns:5000000,deadline_offset_ns:12000000,max_age_ns:18000000,max_skew_ns:181000,lookahead:8,epoch_ns:0},CONTRACT={force_error_N:.004,force_slew_N_s:15,bias_slew_N_s:.015,angle_error_rad:.0004,joint_speed_rad_s:3,common_bias_N:.2,force_prior_N:.6,jacobian_float_allowance_m:1e-12,threshold_Nm:.02,Dmin_Nm:.06,E_Nm:.015,margin_Nm:.001};
const ok=(v,m)=>{if(!v)throw new Error(m)};
const number=x=>typeof x==="number"&&Number.isFinite(x)&&Math.abs(x)<=1e12;
const ns=(x,signed=false)=>Number.isSafeInteger(x)&&(signed||x>=0);
const vector=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(number);
const hex=x=>typeof x==="string"&&/^[0-9a-f]{64}$/.test(x);
function counts(s){
 const r=s.records,out={total:r.length,admitted:r.filter(x=>x.admission==="ready").length,observers:{}};
 METHODS.forEach(k=>out.observers[k]={ready:r.filter(x=>x.observers[k].status==="ready").length,alarms:r.filter(x=>x.observers[k].alarm===true).length});
 out.reference_available=r.filter(x=>x.reference.state==="available_conditional").length;
 out.reference_abstain=r.filter(x=>x.reference.attribution==="abstain").length;
 out.operational_certified=r.filter(x=>x.reference.premise==="certain_conditional").length;
 if(s.evaluation_truth!==null){
  out.truth_scored=0;out.truth_eligible=0;
  for(const t of s.evaluation_truth){const v=r[t.sequence].observers.gmo10.residual_Nm;if(v===null)continue;out.truth_scored++;const d=t.external_torque_Nm;
   if(Math.max(...d.map(Math.abs))>=.06&&Math.max(...d.map((x,j)=>Math.abs(x-v[j])))<=.015)out.truth_eligible++}
 }
 return out
}
function equal(a,b){if(typeof a!==typeof b)return false;if(a===null||b===null||typeof a!=="object")return a===b;return Object.keys(a).length===Object.keys(b).length&&Object.keys(a).every(k=>Object.hasOwn(b,k)&&equal(a[k],b[k]))}
function finiteTree(o){if(o===null||typeof o==="boolean"||typeof o==="string")return true;if(typeof o==="number")return ns(o,true)||number(o);if(typeof o==="object")return Object.values(o).every(finiteTree);return false}
function validate(d){
 ok(d&&d.schema_version==="mirror-phantom-laboratory/1.0"&&d.software_version==="0.6.0"&&d.adaptation==="HOLD"&&equal(d.units,UNITS)&&hex(d.protocol_sha256),"Unsupported interface/version");
 ok(Array.isArray(d.scenarios)&&d.scenarios.length>0&&d.scenarios.length<=12,"Scenario count");
 const seen=new Set();
 for(const s of d.scenarios){
  ok(s&&typeof s.id==="string"&&/^[a-zA-Z0-9_-]{1,80}$/.test(s.id)&&!seen.has(s.id)&&["synthetic_measurement","prerecorded_simulation"].includes(s.source_kind)&&hex(s.source_sha256)&&s.adaptation==="HOLD","Invalid scenario");seen.add(s.id);
  ok(equal(s.config,CONFIG)&&equal(s.reference_contract,CONTRACT),"Unknown timing/reference contract");
  const n=s.model?.joints;ok(Number.isInteger(n)&&n>=1&&n<=4&&vector(s.model.lengths_m,n)&&s.model.lengths_m.every(x=>x>0),"Invalid model");
  ok(Array.isArray(s.records)&&s.records.length>=1&&s.records.length<=10001,"Record count");let last=-1;
  for(let j=0;j<s.records.length;j++){
   const r=s.records[j];ok(r&&r.sequence===j&&ns(r.processing_ns)&&r.processing_ns>last&&r.adaptation==="HOLD","Frame order");last=r.processing_ns;
   const ready=r.admission==="ready";
   if(ready)ok(ns(r.acquisition_ns,true)&&r.acquisition_ns<=last&&ns(r.acquisition_uncertainty_ns)&&r.host_age_ns===last-r.acquisition_ns&&vector(r.joint_position_rad,n),"Timestamp/position");
   else ok(["missing_or_invalid","required_skew"].includes(r.admission)&&[r.acquisition_ns,r.acquisition_uncertainty_ns,r.host_age_ns,r.joint_position_rad].every(x=>x===null),"Unavailable timestamps");
   ok(r.observers&&Object.keys(r.observers).length===METHODS.length,"Observer count");
   for(const k of METHODS){const v=r.observers[k];ok(v&&["ready","warmup","unavailable"].includes(v.status),"Observer status");
    if(v.status==="ready")ok(ready&&vector(v.residual_Nm,n)&&typeof v.alarm==="boolean"&&v.alarm===(Math.max(...v.residual_Nm.map(Math.abs))>.02),"Ready observer");
    else ok(v.residual_Nm===null&&v.alarm===null,"Unavailable must be null")}
   const f=r.reference;ok(f&&["unavailable","inconsistent","numerical_failure","available_conditional"].includes(f.state)&&["abstain","external_required","below_threshold"].includes(f.attribution)&&["unavailable","certain_conditional","possible_in_outer_box","excluded_by_outer_box"].includes(f.premise),"Reference state");
   if(f.state==="available_conditional"){
    ok(ready&&Array.isArray(f.torque_interval_Nm)&&f.torque_interval_Nm.length===n&&f.torque_interval_Nm.every(x=>vector(x,2)&&x[0]<=x[1]),"Reference interval");
    ok(vector(f.amplitude_bounds_Nm,2)&&f.amplitude_bounds_Nm[0]>=0&&f.amplitude_bounds_Nm[0]<=f.amplitude_bounds_Nm[1],"Reference magnitude");
    ok((f.error_upper_Nm===null||number(f.error_upper_Nm)&&f.error_upper_Nm>=0)&&(f.budget_lower_Nm===null||number(f.budget_lower_Nm)),"Reference margin");
    if(r.observers.gmo10.status!=="ready")ok(f.premise==="unavailable"&&f.error_upper_Nm===null&&f.budget_lower_Nm===null,"Premise without residual");
    if(f.premise==="certain_conditional")ok(r.observers.gmo10.status==="ready"&&f.amplitude_bounds_Nm[0]>=.06&&f.error_upper_Nm!==null&&f.error_upper_Nm<=.015,"Invalid certain premise");
   }else ok(f.torque_interval_Nm===null&&f.attribution==="abstain"&&f.premise==="unavailable","Unavailable reference");
  }
  if(s.evaluation_truth!==null){ok(s.source_kind==="prerecorded_simulation"&&Array.isArray(s.evaluation_truth)&&s.evaluation_truth.length<=s.records.length,"Truth scope");let prev=-1;for(const t of s.evaluation_truth){ok(Number.isSafeInteger(t.sequence)&&t.sequence>prev&&t.sequence<s.records.length&&vector(t.external_torque_Nm,n),"Truth order/shape");prev=t.sequence}}
  ok(equal(counts(s),s.metrics),"Metrics disagree");ok(s.shadow===null||s.shadow?.adaptation==="HOLD","Shadow mode");
 }
 ok(finiteTree(d),"Nonfinite/out-of-range input");ok(new TextEncoder().encode(JSON.stringify(d)).length<=8000000,"Too large");return d
}
function parse(raw){ok(typeof raw==="string"&&new TextEncoder().encode(raw).length<=8000000,"Too large");return validate(JSON.parse(raw))}
function fk(q,lengths){ok(vector(q,lengths.length)&&vector(lengths,lengths.length)&&lengths.length>=1&&lengths.length<=4,"FK dimensions");let a=0,x=0,y=0;const p=[[0,0]];for(let j=0;j<q.length;j++){a+=q[j];x+=lengths[j]*Math.cos(a);y+=lengths[j]*Math.sin(a);p.push([x,y])}return p}
function gmo(t,p,u,gain=10){ok(Array.isArray(t)&&t.length>0&&vector(p,t.length)&&vector(u,t.length)&&t.every(number)&&number(gain)&&gain>0,"GMO inputs");const r=[0];for(let j=1;j<t.length;j++){const dt=t[j]-t[j-1];ok(dt>0,"GMO time");const b=gain*dt/2;r.push(((1-b)*r[j-1]+gain*(p[j]-p[j-1]-dt*(u[j]+u[j-1])/2))/(1+b))}return r}
function margin(D,E,z,h){ok([D,E,z,h].every(number)&&D>=0&&E>=0&&h>=0,"Margin");return D-E-Math.abs(z)-h}
function lossStep(lower,nominal,direction){ok([lower,nominal,direction].every(number)&&direction>0,"Positive scalar direction only");return Math.max(0,2*(lower-nominal)/direction)}
function oscillator(steps=2000,dt=.0005){ok(Number.isInteger(steps)&&steps>0&&steps<=20000&&number(dt)&&dt>0&&dt<=.001,"Toy timestep");const omega2=80*(1/.006+1/.010);let x=.01,v=0;const series=[x];
 for(let j=0;j<steps;j++){const a=-omega2*x,k1x=v,k1v=a,k2x=v+dt*k1v/2,k2v=-omega2*(x+dt*k1x/2),k3x=v+dt*k2v/2,k3v=-omega2*(x+dt*k2x/2),k4x=v+dt*k3v,k4v=-omega2*(x+dt*k3x);x+=dt*(k1x+2*k2x+2*k3x+k4x)/6;v+=dt*(k1v+2*k2v+2*k3v+k4v)/6;series.push(x)}
 return series
}
const api={parse,validate,counts,fk,gmo,margin,lossStep,oscillator};root.MPLab=api;if(typeof module!=="undefined")module.exports=api
})(globalThis);
