"use strict";
const assert=require("node:assert/strict"),fs=require("node:fs"),P=require("../web/physics.js"),V=require("../web/render3d.js"),old=require("../src/mirror_phantom/browser.js");
const dir="fixtures/",read=p=>JSON.parse(fs.readFileSync(p,"utf8"));
const fix=read(dir+"independent-live-reference.json"),six=read(dir+"browser-direct-reference.json");
const md=(a,b)=>Math.max(...a.flat(Infinity).map((x,i)=>Math.abs(x-b.flat(Infinity)[i])));let max=0,maxJ=0,spd=0;
for(const x of fix.states){const a=P.terms(x.q,x.v,x.payload,x.extra);for(const k of ["M","bias","grad","J"])max=Math.max(max,md(a[k],x.expected[k]));
 max=Math.max(max,Math.abs(a.potential-x.expected.potential));assert(a.M[0][0]>0&&a.M[0][0]*a.M[1][1]-a.M[0][1]**2>0);spd++;
 const eps=1e-6;for(let j=0;j<2;j++){const qp=x.q.slice(),qm=x.q.slice();qp[j]+=eps;qm[j]-=eps;const b=V.points(qp,P.L).at(-1),c=V.points(qm,P.L).at(-1);for(let k=0;k<2;k++)maxJ=Math.max(maxJ,Math.abs((b[k]-c[k])/(2*eps)-a.J[k][j]))}
}
assert(max<1e-10);assert(maxJ<1e-7);
const eq=P.terms([0,0],[0,0]);assert(md(eq.M,[[.017696,.004416],[.004416,.001536]])<1e-12);assert(md(eq.grav,[.729864,.141264])<1e-12);assert(P.norm(P.acceleration([0,0],[0,0],eq.grav,[0,0]))<1e-12);
const ref=fix.trajectory;function integrate(h){let y=ref.initial.slice(),states=[y];for(let j=1;j<ref.t.length;j++){const end=ref.t[j],steps=Math.round(.005/h);for(let a=0;a<steps;a++)y=P.rk4(y,end-.005+a*h,h,(s,t)=>P.plantDerivative(s,t,ref.config));states.push(y)}return md(states,ref.expected)}
const error=integrate(.005),half=integrate(.0025);assert(error<2e-5&&half<error);
const r=old.gmo(six.t,six.p,six.u);assert(md(r,six.gmo)<1e-12);assert(md(old.fk(six.q,six.lengths),six.points)<1e-12);assert(md(old.oscillator(),six.oscillator)<1e-5);
let g=[0,0],initial=[0,0],first=null;for(let k=1;k<=40;k++){g=P.gmoNext(g,initial,[k*.005*.06,0],[0,0],[0,0],.005);initial=[k*.005*.06,0];assert(Math.abs(g[0]-.06*(1-(.975/1.025)**k))<1e-12);if(first===null&&g[0]>.02)first=k}assert.equal(first,9);
const noForce=new P.Simulation({...P.DEFAULT,a1:0,a2:0,frequency:.5,force:0,noise:0});for(let k=0;k<200;k++)noForce.step();assert(P.norm(noForce.history.at(-1).obs.r)<1e-9);
const e=P.ewma(.06,.1,.02,30);assert.equal(e.find(x=>!x.adaptive).k,11);assert(e.every(x=>x.fixed));
assert(Math.abs(old.margin(.06,.015,.024,.02)-.001)<1e-12);const a=P.ambiguity(.03,.2);assert(Math.abs(a.deltaForce-.2943)<1e-12&&a.compatible&&!P.ambiguity(.03,.1).compatible);
const wide=P.reference([0,0],[0,.2],[0,.2],.2);assert(wide.lower===0);
assert.equal(P.reference([0,0],[0,.2],[0,.3],.2),null);
const configs=[{...P.DEFAULT,force:0,payload:0,friction:0,a1:.7,a2:.9,frequency:1},{...P.DEFAULT,payload:.2,friction:.08,force:.6,frequency:1,a1:.7,a2:.9,noise:1},...["encoder_bias","torque_bias","dropout","common_force","disagree"].map(fault=>({...P.DEFAULT,fault,noise:1,biasBound:.1}))];
let frames=0,budget=0,cert=0,maxstep=0,drop=0;const failures=[];const times=[];
for(const c of configs){const s=new P.Simulation(c);for(let k=0;k<2500;k++){const start=performance.now(),f=s.step(),elapsed=performance.now()-start;times.push(elapsed);maxstep=Math.max(maxstep,elapsed);frames++;
 assert(f.q.every(Number.isFinite)&&f.tau.every(x=>Number.isFinite(x)&&Math.abs(x)<=2.5));
 if(f.dropout){drop++;assert.equal(f.obs,null);assert.equal(f.measured,null)}
 if(f.obs?.r){assert.equal(f.obs.fixed,f.obs.publicWarning);if(f.obs.publicBudget>=0)budget++;if(f.obs.premise)cert++}
 if(k===0)assert.equal(f.obs.r,null);
 if(k===39)assert.equal(f.obs.box,null);
 if(k===40&&c.fault!=="dropout")assert(f.obs.box!==null);
 }assert(s.history.length<=P.MAX_HISTORY)}
const good=new P.Simulation({...P.DEFAULT,noise:0,biasBound:0,pattern:"sustained",force:.4});for(let k=0;k<800;k++){const f=good.step();if(f.obs?.r)assert.equal(f.obs.fixed,f.obs.publicWarning);if(f.obs?.publicBudget>=0)budget++}
const f1=new P.Simulation(P.DEFAULT,42),f2=new P.Simulation(P.DEFAULT,42);for(let k=0;k<100;k++)assert.deepEqual(f1.step(),f2.step());
let r1=new P.Observer(P.config()),r2=new P.Observer(P.config());for(let k=0;k<30;k++){const m={t:k*.005,q:[.1,.2],v:[.1,.2],tau:[.06,.02],f1:[0,0],f2:[0,0]};assert.deepEqual(r1.step(m),r2.step(m))};const prev=JSON.stringify(r1.last);assert.equal(r2.step(null),null);assert.equal(JSON.stringify(r1.last),prev);
assert.throws(()=>P.config({payload:-1}));assert.throws(()=>P.config({fault:"unknown"}));
const data=read(dir+"replay-data.json");assert.equal(data.cases.length,20);let common=0,eligible=0;for(const s of data.cases){common+=s.sequence.length;eligible+=s.truth.eligible.filter(Boolean).length;assert.deepEqual(s.alarms.gmo10,s.alarms.public)}
assert.equal(common,11060);assert.equal(eligible,1134);
times.sort((a,b)=>a-b);const out={independent_states:spd,max_dynamics_difference:max,max_finite_difference_J:maxJ,rk4_max_error:error,rk4_half_step_max_error:half,stage6a_fk_gmo_oscillator_rechecked:true,gmo_first_alarm_update:first,ewma_first_suppressed_update:11,stress_frames:frames,dropout_frames:drop,nonnegative_public_budgets:budget,operational_premises_in_stress:cert,public_fixed_mask_mismatches:0,compute_p95_ms:times[Math.ceil(.95*times.length)-1],compute_max_ms:maxstep,bounded_history:P.MAX_HISTORY,archive_cases:20,archive_common:common,archive_eligible:eligible,deterministic_regression:true,pass:true};
fs.mkdirSync("results/verification",{recursive:true});fs.writeFileSync("results/verification/browser-numerics.json",JSON.stringify(out,null,2));console.log(out);
