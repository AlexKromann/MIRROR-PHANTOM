/* Private offline laboratory controller; no upload, network API, telemetry or active-model updates. */
(function(){
"use strict";
const $=id=>document.getElementById(id),P=MP6C,V=MPView,T=(id,v)=>{$(id).textContent=String(v)},n=(x,d=3)=>Number.isFinite(x)?x.toFixed(d):"Unavailable",N=(v,i)=>v&&Number.isFinite(v[i])?v[i]:null,
 labels={gmo10:"Fixed GMO10",gmo15:"Fixed GMO15",box200:"Box200",torque_gmo10:"Independent torque GMO10*",shared:"Shared budget",public:"Observable budget + fixed fallback",robust_or:"Fixed OR common robust*",aci:"Observed-score ACI"};
const color={blue:"#245cc5",gray:"#76859a",teal:"#087e77",orange:"#bb5c26",violet:"#7454b0",band:"rgba(82,132,171,.2)"};
const runtimeErrors=[];
function recordError(error){if(runtimeErrors.length<16)runtimeErrors.push(String(error).slice(0,256))}
window.addEventListener("error",e=>recordError(e.message||e.error||"resource error"));
window.addEventListener("unhandledrejection",e=>recordError(e.reason));
let mode="live",simulation,liveSample,liveRunning=false,replayRunning=false,archive=null,replayIndex=0,loadToken=0,credit=0,lastTick=0,lastPaint=0,replayRequest=null;
let boot,byId;
const cache=new Map();
function assert(ok,msg){if(!ok)throw Error(msg)}
try{
 const source=$("archive").textContent;
 assert(source.length<=16_000_000,"Archive index size");
 boot=JSON.parse(source);
 assert(boot.schema==="mirror-phantom-6c-replay/1.0"&&boot.adaptation==="HOLD","Archive index schema");
 assert(Array.isArray(boot.index)&&boot.index.length===20,"Archive index count");
 const digest=/^[0-9a-f]{64}$/;
 for(const row of boot.index){
  assert(/^68(?:11|12)-[a-z_]{1,24}$/.test(row.id)&&[2,3].includes(row.n),"Archive index entry");
  assert(Number.isInteger(row.bytes)&&row.bytes>0&&row.bytes<=1_200_000&&digest.test(row.sha256),"Archive index integrity");
  assert(row.source&&["series_sha256","packets_sha256","plant_sha256"].every(k=>digest.test(row.source[k])),"Archive source identity");
 }
 byId=new Map(boot.index.map(row=>[row.id,row]));
 assert(byId.size===20&&byId.has(boot.initial?.id),"Archive index identity");
 if(boot.offline)assert(Object.keys(boot.offline).length===20&&Array.from(byId.keys()).every(id=>Object.hasOwn(boot.offline,id)),"Offline case index");
 for(const k of Object.keys(labels)){
  const pair=boot.aggregate?.sustained?.[k];
  assert(Array.isArray(pair)&&pair.length===2&&pair.every(Number.isSafeInteger)&&pair[0]>=0&&pair[0]<=pair[1]&&pair[1]>0&&pair[1]<=11060,"Archive summary");
 }
 cache.set(boot.initial.id,validateArchive(boot.initial));
}catch(error){
 T("appError","Laboratory unavailable: invalid release archive.");
 $("appError").hidden=false;
 $("main").querySelectorAll("button,input,select").forEach(control=>{control.disabled=true});
 recordError(error);
 return;
}
function validateArchive(s){
 assert(s&&byId.has(s.id)&&Object.keys(byId.get(s.id).source).every(k=>s.source[k]===byId.get(s.id).source[k])&&s.shadow.adaptation==="HOLD"&&s.n===byId.get(s.id).n,"Invalid archived scenario");
 const m=s.sequence.length,dim=s.n,vec=v=>Array.isArray(v)&&v.length===dim&&v.every(Number.isFinite);
 assert(Object.keys(s.residuals).sort().join()===["box200","gmo10","gmo15","torque_gmo10"].join()&&Object.keys(s.alarms).length===8&&Object.keys(labels).every(k=>Array.isArray(s.alarms[k])&&s.alarms[k].length===m),"Archive methods");
 assert(Object.keys(s.references).sort().join()==="anchored,common,trusted","Archive reference tiers");
 assert(Number.isInteger(dim)&&dim>=2&&dim<=3&&m===553&&s.lengths.length===dim&&s.lengths.every(x=>Number.isFinite(x)&&x>0),"Archive shape");
 for(let i=0;i<m;i++){assert(Number.isInteger(s.sequence[i])&&(i===0||s.sequence[i]>s.sequence[i-1])&&Number.isFinite(s.t[i])&&(i===0||s.t[i]>s.t[i-1])&&Number.isFinite(s.processing[i])&&s.processing[i]>=s.t[i]&&vec(s.q[i]),"Archive timing");
  for(const [k,v] of Object.entries(s.residuals)){assert(vec(v[i])&&s.alarms[k][i]=== (P.norm(v[i])>.02),"Observer/mask mismatch")}
  for(const v of Object.values(s.alarms))assert(typeof v[i]==="boolean","Invalid mask");
  assert(s.alarms.public[i]===s.alarms.gmo10[i]&&vec(s.truth.external[i])&&vec(s.truth.transmitted[i]),"Archive truth shape");
  for(const ref of Object.values(s.references))assert(typeof ref.valid[i]==="boolean"&&(ref.valid[i]?vec(ref.lo[i])&&vec(ref.hi[i])&&ref.lo[i].every((x,j)=>x<=ref.hi[i][j]):ref.lo[i]===null&&ref.hi[i]===null),"Reference interval");
 }
 return s;
}
function fail(e){liveRunning=replayRunning=false;T("appError","Laboratory stopped: "+e.message);$("appError").hidden=false;syncButtons()}
function panel(name){
 if(!["live","replay","math","research"].includes(name))return;
 liveRunning=replayRunning=false;credit=0;mode=name;
 for(const id of ["live","replay","math","research"])$(id).hidden=id!==name;
 document.querySelectorAll("[data-tab]").forEach(b=>{if(b.dataset.tab===name)b.setAttribute("aria-current","page");else b.removeAttribute("aria-current")});
 syncButtons();requestAnimationFrame(paint);
}
document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>panel(b.dataset.tab));
document.querySelectorAll("[data-open]").forEach(b=>b.onclick=e=>{e.preventDefault();panel(b.dataset.open);$(b.dataset.open).focus()});
function canvas(id){return V.surface($(id))}
function plot(id,ts,lines,band=null,cursor=null,units="N·m",timeLabel="s"){
 const {ctx,w,h}=canvas(id);ctx.clearRect(0,0,w,h);const left=46,right=13,top=17,bottom=29,W=Math.max(2,w-left-right),H=Math.max(2,h-top-bottom);
 const bounds=[0];for(const line of lines)for(const x of line.values)if(Number.isFinite(x))bounds.push(x);
 if(band)for(const v of [...band.low,...band.high])if(Number.isFinite(v))bounds.push(v);
 let lo=Math.min(...bounds),hi=Math.max(...bounds);if(hi-lo<.005){lo-=.003;hi+=.003}let pad=(hi-lo)*.08;lo-=pad;hi+=pad;
 const start=ts[0]??0,end=ts.at(-1)??1,X=t=>left+(t-start)/(end-start||1)*W,Y=v=>top+H*(hi-v)/(hi-lo);
 ctx.font="10px Segoe UI, sans-serif";ctx.fillStyle="#597084";ctx.textAlign="right";
 for(let k=0;k<5;k++){const v=hi-(hi-lo)*k/4,yy=Y(v);ctx.strokeStyle="#e1e8f0";ctx.beginPath();ctx.moveTo(left,yy);ctx.lineTo(left+W,yy);ctx.stroke();ctx.fillText(v.toFixed(Math.abs(hi-lo)<.1?3:2),left-5,yy+3)}
 ctx.textAlign="left";ctx.fillText(units,5,11);
 for(let k=0;k<=4;k++){const t=start+(end-start)*k/4,xx=X(t);ctx.textAlign=k===4?"right":k===0?"left":"center";ctx.fillText(t.toFixed(timeLabel==="updates"?0:1)+" "+timeLabel,xx,h-9)}
 if(band){ctx.fillStyle=color.band;let seg=[];function fill(){if(seg.length){ctx.beginPath();seg.forEach((i,j)=>j?ctx.lineTo(X(ts[i]),Y(band.high[i])):ctx.moveTo(X(ts[i]),Y(band.high[i])));seg.slice().reverse().forEach(i=>ctx.lineTo(X(ts[i]),Y(band.low[i])));ctx.closePath();ctx.fill()}seg=[]}
  for(let i=0;i<ts.length;i++){if(Number.isFinite(band.low[i])&&Number.isFinite(band.high[i]))seg.push(i);else fill()}fill();
 }
 for(const line of lines){ctx.strokeStyle=line.color;ctx.lineWidth=line.width||1.8;ctx.setLineDash(line.dash||[]);ctx.beginPath();let on=false;for(let i=0;i<ts.length;i++){const v=line.values[i];if(!Number.isFinite(v)){on=false;continue}if(on)ctx.lineTo(X(ts[i]),Y(v));else ctx.moveTo(X(ts[i]),Y(v));on=true}ctx.stroke()}
 ctx.setLineDash([]);if(cursor!==null){ctx.strokeStyle="#1d3654";ctx.lineWidth=1.1;ctx.setLineDash([4,4]);ctx.beginPath();ctx.moveTo(X(cursor),top);ctx.lineTo(X(cursor),top+H);ctx.stroke();ctx.setLineDash([])}
}
function cameraFor(prefix){return{az:+$(prefix+"Az").value,el:+$(prefix+"El").value,zoom:+$(prefix+"Zoom").value}}
function bindCamera(prefix){const c=$(prefix+"Robot");for(const k of ["Az","El","Zoom"])$(prefix+k).oninput=()=>mode===prefix&&paint();
 $(prefix+"CameraReset").onclick=()=>{$(prefix+"Az").value=32;$(prefix+"El").value=19;$(prefix+"Zoom").value=1;paint()};
 let drag=null;c.addEventListener("pointerdown",e=>{drag={x:e.clientX,y:e.clientY,az:+$(prefix+"Az").value,el:+$(prefix+"El").value};c.setPointerCapture(e.pointerId)});
 c.addEventListener("pointermove",e=>{if(!drag)return;$(prefix+"Az").value=Math.max(-180,Math.min(180,drag.az+(e.clientX-drag.x)*.5));$(prefix+"El").value=Math.max(-15,Math.min(70,drag.el-(e.clientY-drag.y)*.35));paint()});
 const stop=()=>{drag=null};c.addEventListener("pointerup",stop);c.addEventListener("pointercancel",stop);c.addEventListener("lostpointercapture",stop);
}
bindCamera("live");bindCamera("replay");
const numeric=["a1","a2","frequency","payload","friction","force","direction","noise","biasBound","alpha"];
const units={a1:[2," rad"],a2:[2," rad"],frequency:[2," Hz"],payload:[3," kg"],friction:[3," N·m·s/rad"],force:[2," N"],direction:[0,"°"],noise:[2,"×"],biasBound:[2," N"],alpha:[2,""]};
function getConfig(){const r={};for(const id of numeric){r[id]=+$(id).value;const [digits,u]=units[id];T("o-"+id,r[id].toFixed(digits)+u)}for(const id of ["pattern","fault"])r[id]=$(id).value;return r}
function liveReset(){liveRunning=false;credit=0;$("appError").hidden=true;simulation=new P.Simulation(getConfig());liveSample=simulation.step();syncButtons();paint()}
function syncButtons(){T("livePlay",liveRunning?"Ⅱ Pause":"▶ Run");T("liveState",liveRunning?"Running":"Paused");T("replayPlay",replayRunning?"Ⅱ Pause":"▶ Play");T("replayState",replayRunning?"Playing":"Paused")}
for(const id of numeric)$(id).oninput=()=>{try{liveReset()}catch(e){fail(e)}};
for(const id of ["pattern","fault"])$(id).onchange=()=>{try{liveReset()}catch(e){fail(e)}};
$("livePreset").onclick=()=>{for(const [k,v] of Object.entries(P.DEFAULT))$(k).value=String(v);liveReset()};
$("livePlay").onclick=()=>{liveRunning=!liveRunning;credit=0;syncButtons()};
$("liveStep").onclick=()=>{try{liveRunning=false;liveSample=simulation.step();syncButtons();paint()}catch(e){fail(e)}};
$("liveReset").onclick=liveReset;$("liveJoint").onchange=paint;$("liveTruth").onchange=paint;$("liveSpeed").onchange=()=>credit=0;
function livePaint(){
 if(!liveSample)return;
 const s=liveSample,j=+$("liveJoint").value,truth=$("liveTruth").checked,m=s.measured,o=s.obs,H=simulation.history,ts=H.map(r=>r.t),q=truth?s.q:m?.q;
 V.draw($("liveRobot"),q,P.L,{...cameraFor("live"),payload:simulation.c.payload,force:truth?s.force:null});
 T("liveTime",n(s.t)+" s");$("liveRobot").setAttribute("aria-label",truth?"3D simulated plant truth pose and optional force; orbit controls below":"3D measured robot pose; orbit controls below");T("q1-value",m?n(m.q[0])+" rad":"Unavailable");T("q2-value",m?n(m.q[1])+" rad":"Unavailable");T("res-value",o?.r?n(P.norm(o.r))+" N·m":"—");T("warn-value",warning(o?.fixed));
 const range=o?.ref?.interval[j];
 T("liveJointReading","J"+(j+1)+" at "+n(s.t)+" s. Motor command "+n(s.tau[j])+", measured torque "+n(m?.tau[j])+", fixed residual "+n(o?.r?.[j])+", conditional interval "+(range?n(range[0])+" to "+n(range[1]):"unavailable")+(truth?", simulated external torque "+n(s.truth[j]):"")+". Torques in N·m.");
 const torque=[{color:color.blue,values:H.map(r=>r.tau[j])},{color:color.gray,dash:[4,3],values:H.map(r=>N(r.measured?.tau,j))}];if(truth)torque.push({color:color.orange,values:H.map(r=>r.truth[j])});
 plot("liveTorque",ts,torque);
 plot("liveObserver",ts,[{color:color.teal,values:H.map(r=>N(r.obs?.r,j))},{color:color.violet,values:H.map(r=>N(r.obs?.box,j))},{color:color.orange,values:H.map(r=>r.obs?.adaptive?Math.abs(r.obs.adaptive[j]):null)},{color:color.gray,dash:[4,4],values:H.map(()=>.02)}],{low:H.map(r=>r.obs?.ref?.interval[j]?.[0]??null),high:H.map(r=>r.obs?.ref?.interval[j]?.[1]??null)});
 T("liveFixed",warning(o?.fixed));T("liveAdaptive",warning(o?.adaptiveWarning));T("livePublic",warning(o?.publicWarning));
 T("liveRef",!o?.ref?"Unavailable / abstain":o.ref.lower>.02?"External required (conditional)":o.ref.upper<=.02?"Below threshold (conditional)":"Abstain");
 T("livePremise",o?.premise===null||o?.premise===undefined?"Unavailable":o.premise?"Certain under assumptions":"Uncertified");
 T("liveBudget",n(o?.publicBudget));
 T("liveAssumption",s.dropout?"Required packet unavailable; observer reset.":s.contractViolation?"Scoring-only fault exceeds the declared measurement contract. Any apparently certain result is physically unsupported.":truth?"Plant pose and force are simulated truth; estimator uses noisy measurements only.":"Measured pose displayed; simulated truth hidden. Mechanical adaptation HOLD.");
}
function warning(x){return x===true?"Warning":x===false?"Clear":"Unavailable / warmup"}
function loadCase(id){
 const token=++loadToken;replayRequest?.abort();replayRequest=null;replayRunning=false;credit=0;syncButtons();$("replayError").hidden=true;
 function activate(s){if(token!==loadToken)return;archive=s;$("replayContent").hidden=false;$("replayPlay").disabled=false;$("replayStep").disabled=false;$("replayReset").disabled=false;$("scrub").disabled=false;replayIndex=0;$("scrub").max=s.sequence.length-1;$("scrub").value=0;
  $("replayJoint").replaceChildren();for(let j=0;j<s.n;j++){const o=document.createElement("option");o.value=j;o.textContent="J"+(j+1);$("replayJoint").append(o)}
  const rows=$("caseCounts");rows.replaceChildren();for(const [k,label] of Object.entries(labels)){const tr=document.createElement("tr"),a=document.createElement("td"),b=document.createElement("td");a.textContent=label;b.textContent=s.alarms[k].filter(Boolean).length+" / "+s.sequence.length;tr.append(a,b);rows.append(tr)}
  T("replayCaseInfo",s.id+" · "+s.condition.replaceAll("_"," ")+" · archived sampled numerical gate "+(s.verification?"passed":"failed"));T("replayGeom",s.n+"R measured link encoder pose");paint();
 }
 archive=null;$("replayContent").hidden=true;
 for(const k of ["replayPlay","replayStep","replayReset","scrub"])$(k).disabled=true;
 T("replayCaseInfo","Loading archived case…");
 const reject=e=>{if(token===loadToken){T("replayCaseInfo","Replay unavailable. Choose another scenario or retry.");T("replayError",String(e.message).slice(0,256));$("replayError").hidden=false}};
 const known=byId.get(id);
 if(!known){reject(Error("Unknown scenario"));return}
 if(cache.has(id)){activate(cache.get(id));return}
 if(location.protocol==="file:"&&!boot.offline){reject(Error("Open offline.html for local replay"));return}
 const accept=v=>{
  if(token!==loadToken)return;
  assert(v?.id===id,"Replay case identity");
  const validated=validateArchive(v);
  cache.set(id,validated);
  while(cache.size>3)cache.delete(cache.keys().next().value);
  activate(validated);
 };
 if(boot.offline){try{accept(boot.offline[id])}catch(e){reject(e)}return}
 const controller=new AbortController();replayRequest=controller;
 const deadline=setTimeout(()=>controller.abort(),8000);
 (async()=>{const response=await fetch("data/"+id+".json",{credentials:"omit",cache:"no-cache",redirect:"error",signal:controller.signal});
 assert(response.ok,"Unable to load replay asset");
 assert(response.body&&/^application\/json(?:\s*;|$)/i.test(response.headers.get("Content-Type")||""),"Unexpected replay content type");
 assert(Number.isInteger(known.bytes)&&known.bytes>0&&known.bytes<=1200000,"Replay asset size mismatch");
 const bytes=new Uint8Array(known.bytes),reader=response.body.getReader();let offset=0;
 while(true){const {done,value}=await reader.read();if(done)break;
  if(offset+value.byteLength>bytes.byteLength){await reader.cancel();throw Error("Replay asset size mismatch")}
  bytes.set(value,offset);offset+=value.byteLength;
 }
 assert(offset===bytes.byteLength,"Replay asset size mismatch");
 assert(globalThis.crypto?.subtle,"Replay integrity requires secure context");
 const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");
 assert(digest===known.sha256,"Replay asset digest mismatch");
 accept(JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes)));
 })().catch(e=>reject(e.name==="AbortError"?Error("Replay request timed out"):e)).finally(()=>{clearTimeout(deadline);controller.abort();if(replayRequest===controller)replayRequest=null});
}
for(const s of boot.index){const o=document.createElement("option");o.value=s.id;o.textContent=s.id+" · "+s.n+"R";$("caseSelect").append(o)}
$("caseSelect").value=boot.initial.id;$("caseSelect").onchange=()=>{try{loadCase($("caseSelect").value)}catch(e){fail(e)}};
$("replayPlay").onclick=()=>{if(!archive)return;if(replayIndex===archive.sequence.length-1)replayIndex=0;replayRunning=!replayRunning;credit=0;syncButtons();paint()};
$("replayStep").onclick=()=>{if(!archive)return;replayRunning=false;replayIndex=Math.min(archive.sequence.length-1,replayIndex+1);syncButtons();paint()};
$("replayReset").onclick=()=>{replayRunning=false;replayIndex=0;syncButtons();paint()};
$("scrub").oninput=()=>{replayRunning=false;replayIndex=+$("scrub").value;syncButtons();paint()};
for(const id of ["replayJoint","refTier","replayTruth","recAlgorithm"])$(id).onchange=paint;
$("replaySpeed").onchange=()=>credit=0;
function alarmsPlot(s,i){
 const {ctx,w,h}=canvas("recAlarm");ctx.clearRect(0,0,w,h);const start=s.t[0],end=s.t.at(-1),left=12,right=12,X=t=>left+(w-left-right)*(t-start)/(end-start);
 const keys=["gmo10","shared","public"],cols=[color.teal,color.orange,color.violet];
 keys.forEach((k,j)=>{const y=13+j*25;ctx.fillStyle="#e5ebf2";ctx.fillRect(left,y,w-left-right,11);ctx.fillStyle=cols[j];for(let a=0;a<s.t.length;a++)if(s.alarms[k][a])ctx.fillRect(X(s.t[a]),y,Math.max(1,(w-left-right)/s.t.length),11)});
 ctx.strokeStyle="#263d5a";ctx.beginPath();ctx.moveTo(X(s.t[i]),5);ctx.lineTo(X(s.t[i]),h-18);ctx.stroke();ctx.fillStyle="#526178";ctx.font="11px Segoe UI";ctx.fillText(n(start,2)+" s",left,h-5);ctx.textAlign="right";ctx.fillText(n(end,2)+" s",w-right,h-5)
}
function replayPaint(){
 if(!archive)return;const s=archive,i=replayIndex,j=+$("replayJoint").value,tier=$("refTier").value,f=s.references[tier],truth=$("replayTruth").checked,k=$("recAlgorithm").value;
 $("scrub").value=i;T("replayTime",n(s.processing[i])+" s");T("replayPoint","Sequence "+s.sequence[i]+" · acquired "+n(s.t[i],4)+" s · processed "+n(s.processing[i],4)+" s · age "+n(s.age_ms[i],3)+" ms");
 V.draw($("replayRobot"),s.q[i],s.lengths,{...cameraFor("replay"),payload:s.payload,force:truth?s.truth.force[i]:null});
 T("recFixed",warning(s.alarms.gmo10[i]));T("recShared",warning(s.alarms.shared[i]));T("recPublic",warning(s.alarms.public[i]));
 T("recRef",!f.valid[i]?"Unavailable / abstain":f.positive[i]?"External required (conditional)":f.negative[i]?"Below threshold":"Abstain");
 T("recPremise",!f.valid[i]?"Unavailable":f.certain[i]?"Certain under assumptions":"Uncertified");
 T("recShadow",s.sequence[i]<s.shadow.issue_sequence?"Pending prefix":s.shadow.status.replaceAll("_"," "));
 T("recAngles","Measured pose: "+s.q[i].map((x,j)=>"J"+(j+1)+" "+n(x)+" rad").join(" · ")+" | residual "+n(s.residuals[k][i][j])+" N·m");
 T("replayJointReading","J"+(j+1)+", sequence "+s.sequence[i]+". Signed residual "+n(s.residuals[k][i][j])+", conditional interval "+(f.valid[i]?n(f.lo[i][j])+" to "+n(f.hi[i][j]):"unavailable")+(truth?", external torque truth "+n(s.truth.external[i][j])+", transmitted torque truth "+n(s.truth.transmitted[i][j]):"")+". Torques in N·m.");
 const lines=[{color:color.teal,values:s.residuals[k].map(v=>v[j])}];
 if(truth){lines.push({color:color.orange,values:s.truth.external.map(v=>v[j])},{color:color.blue,values:s.truth.transmitted.map(v=>v[j])})}
 plot("recTorque",s.t,lines,{low:f.lo.map(x=>N(x,j)),high:f.hi.map(x=>N(x,j))},s.t[i]);alarmsPlot(s,i);
}
const bars=$("aggregateBars");
for(const [k,label] of Object.entries(labels)){const [num,den]=boot.aggregate.sustained[k],r=document.createElement("div"),name=document.createElement("span"),track=document.createElement("div"),fill=document.createElement("div"),val=document.createElement("b");r.className="bar-row";track.className="track";fill.className="fill";name.textContent=label;fill.style.width=(100*num/den)+"%";val.textContent=(100*num/den).toFixed(1)+"%";val.title=num+" / "+den;track.append(fill);r.append(name,track,val);bars.append(r)}
function mathPaint(){
 const A=+$("ewA").value,alpha=+$("ewAlpha").value,h=+$("ewH").value;
 T("ewAOut",n(A)+" N·m");T("ewAlphaOut",n(alpha,2));T("ewHOut",n(h)+" N·m");
 const rows=P.ewma(A,alpha,h,400),k=rows.findIndex(row=>!row.adaptive);const r=rows.slice(0,Math.max(81,k+11));
 T("ewResult",k===0?"Fixed and initial adaptive score are already at or below threshold.":"First nonwarning after "+k+" applied center updates; immutable fixed warning remains on.");
 plot("ewChart",r.map(x=>x.k),[{color:color.teal,values:r.map(()=>A)},{color:color.orange,values:r.map(x=>x.score)},{color:color.gray,dash:[5,4],values:r.map(()=>h)}],null,k,"N·m","updates");
 const mass=+$("ambMass").value,beta=+$("ambBias").value,a=P.ambiguity(mass,beta);
 T("ambMassOut",n(mass*1000,0)+" g");T("ambBiasOut",n(beta)+" N");T("worldForceA",n(a.A.force,5)+" N");T("worldForceB",n(a.B.force,5)+" N");T("worldBiasA","Common bias "+n(a.A.bias,5)+" N");T("worldBiasB","Common bias "+n(a.B.bias,5)+" N");T("worldMass","+"+n(mass*1000,0)+" g added payload");
 T("worldTorque","Equal static motor holding torques at q = [0, 0]: "+a.holding.map(x=>n(x,6)).join(" / ")+" N·m. Required force difference "+n(a.deltaForce,5)+" N.");
 T("ambResult",mass===0?"Zero mass separation; worlds coincide.":a.compatible?"Both worlds fit the chosen bias bound. Their observations are identical, so mechanical attribution must abstain.":"This exact paired-world example violates the selected bias bound. Other ambiguity may remain.");
 const D=+$("boundD").value,E=+$("boundE").value,h0=+$("boundH").value,spent=+$("boundSpend").value,delta=.001,B=D-E-h0-delta;
 for(const [id,v] of [["boundD",D],["boundE",E],["boundH",h0],["boundSpend",spent]])T(id+"Out",n(v)+" N·m");
 T("boundResult","Budget "+n(B)+" N·m; expenditure "+n(spent)+" N·m. "+(B>=0&&spent<=B+1e-12?"Protected within the stated amplitude and error class.":"No guarantee for this expenditure.")+" Algebraic worst-case margin "+n(MPLab.margin(D,E,spent,h0))+" N·m.");
 const pr=+$("pubR").value,lo=+$("pubLo").value,hi=+$("pubHi").value;
 for(const [id,v] of [["pubR",pr],["pubLo",lo],["pubHi",hi]])T(id+"Out",n(v)+" N·m");
 if(lo>hi){T("pubResult","Empty or inconsistent set. Certification unavailable; fall back to fixed warning ("+warning(Math.abs(pr)>h0)+").");return}
 const l=Math.max(0,lo,-hi),u=Math.max(Math.abs(pr-lo),Math.abs(pr-hi)),b=l-u-h0-delta;
 T("pubResult","L="+n(l)+" U="+n(u)+" Bpub="+n(b)+" N·m. "+(b>=0?"Budget certified under set assumptions; fixed warning already fires.":"Budget unavailable (negative); fixed fallback is "+warning(Math.abs(pr)>h0)+"."));
}
for(const id of ["ewA","ewAlpha","ewH","ambMass","ambBias","boundD","boundE","boundH","boundSpend","pubR","pubLo","pubHi"])$(id).oninput=mathPaint;
function paint(){try{if(mode==="live")livePaint();else if(mode==="replay")replayPaint();else if(mode==="math")mathPaint()}catch(e){fail(e)}}
function tick(now){
 const dt=lastTick?Math.min(.05,(now-lastTick)/1000):0;lastTick=now;
 try{
 if(mode==="live"&&liveRunning){credit+=dt*+$("liveSpeed").value;let count=0;while(credit>=P.DT&&count++<20){credit-=P.DT;liveSample=simulation.step()}}
 else if(mode==="replay"&&replayRunning&&archive){credit+=dt*+$("replaySpeed").value;while(credit>=P.DT&&replayIndex<archive.sequence.length-1){credit-=P.DT;replayIndex++}
  if(replayIndex===archive.sequence.length-1){replayRunning=false;credit=0;syncButtons()}}
 if((liveRunning||replayRunning)&&now-lastPaint>=33){lastPaint=now;paint()}
 // Final archived endpoint must render after auto-stop.
 if(mode==="replay"&&archive&&replayIndex===archive.sequence.length-1&&+$("scrub").value!==replayIndex)paint()
 }catch(e){fail(e)}
 requestAnimationFrame(tick);
}
window.addEventListener("resize",()=>requestAnimationFrame(paint));document.addEventListener("visibilitychange",()=>{if(document.hidden){liveRunning=replayRunning=false;credit=0;syncButtons()}});

// Test-only route: exercises actual DOM handlers using locally available browser CLI.
async function selfCheck(){
 const checks=[];const check=(v,m)=>{assert(v,m);checks.push(m)};
 const set=(id,val,event="input")=>{const el=$(id);el.value=String(val);el.dispatchEvent(new Event(event,{bubbles:true}));checks.push(id+"="+val)};
 const switchTab=name=>{document.querySelector('[data-tab="'+name+'"]').click();paint();check(mode===name,"tab "+name)};
 const result=document.createElement("p");result.className="info";result.id="qualificationResult";result.setAttribute("role","status");$("main").prepend(result);result.textContent="Local browser qualification running…";
 try{
  $("livePlay").click();check(liveRunning,"run");$("livePlay").click();check(!liveRunning,"pause");$("liveStep").click();check(liveSample.t===P.DT,"step");$("liveReset").click();check(liveSample.t===0,"reset");
  for(const [id,v] of Object.entries({a1:.7,a2:.9,frequency:1,payload:.2,friction:.08,force:.6,direction:-180,noise:1,biasBound:.1,alpha:.3}))set(id,v);
  for(const v of ["pulse","rotating","sustained"])set("pattern",v,"change");
  for(const v of ["encoder_bias","torque_bias","common_force","disagree","dropout","none"])set("fault",v,"change");
  for(const id of ["liveAz","liveEl","liveZoom"])set(id,id==="liveZoom"?1.2:40);$("liveCameraReset").click();checks.push("camera reset");
  set("liveJoint",1,"change");set("liveSpeed",2,"change");$("liveTruth").click();$("liveTruth").click();checks.push("truth toggle");
  $("livePreset").click();check(simulation.c.payload===0,"preset");
  set("fault","dropout","change");while(liveSample.t<2.1)liveSample=simulation.step();paint();check(liveSample.obs===null&&$("liveFixed").textContent.includes("Unavailable"),"fault gap");
  switchTab("replay");
  for(const x of boot.index){set("caseSelect",x.id,"change");
   for(let k=0;k<200&&archive?.id!==x.id;k++)await new Promise(r=>setTimeout(r,10));
   check(archive?.id===x.id,"loaded "+x.id);set("scrub",552);check(replayIndex===552,"end "+x.id)}
  set("caseSelect",boot.initial.id,"change");
  for(let k=0;k<200&&archive?.id!==boot.initial.id;k++)await new Promise(r=>setTimeout(r,10));
  check(archive?.id===boot.initial.id,"initial replay");set("scrub",0);check($("recShadow").textContent.includes("Pending"),"prefix pending");set("scrub",400);check(!$("recShadow").textContent.includes("Pending"),"after issue boundary");
  for(const v of ["trusted","anchored","common"])set("refTier",v,"change");for(const v of ["gmo15","box200","torque_gmo10","gmo10"])set("recAlgorithm",v,"change");set("replayJoint",2,"change");$("replayTruth").click();$("replayTruth").click();
  for(const id of ["replayAz","replayEl","replayZoom"])set(id,id==="replayZoom"?1.2:40);$("replayCameraReset").click();checks.push("replay camera reset");
  $("replayReset").click();$("replayStep").click();check(replayIndex===1,"replay step");$("replayPlay").click();check(replayRunning,"replay play");$("replayPlay").click();check(!replayRunning,"replay pause");set("replaySpeed",2,"change");
  switchTab("math");check($("ewResult").textContent.includes("11 applied"),"EWMA exact 11");
  set("ambBias",.1);check($("ambResult").textContent.includes("violates"),"ambiguity control");set("ambBias",.2);
  for(const [id,v] of Object.entries({ewA:.1,ewAlpha:.2,ewH:.03,ambMass:0,boundD:.03,boundE:.04,boundH:.035,boundSpend:.08,pubR:0,pubLo:.1,pubHi:-.1}))set(id,v);
  check($("pubResult").textContent.includes("Empty"),"empty set");
  for(const [id,v] of Object.entries({ewA:.06,ewAlpha:.1,ewH:.02,ambMass:.03,boundD:.06,boundE:.015,boundH:.02,boundSpend:.024,pubR:.06,pubLo:.055,pubHi:.065}))set(id,v);
  check($("pubResult").textContent.includes("already fires"),"same-sample certificate");switchTab("research");
  for(const view of ["live","replay","math","research"]){switchTab(view);check(document.documentElement.scrollWidth<=innerWidth+1,"layout "+view+" "+innerWidth)}
  switchTab("live");$("livePreset").click();for(let k=0;k<450;k++)liveSample=simulation.step();paint();
  check($("appError").hidden,"no app error");check(runtimeErrors.length===0,"no captured runtime errors");const nonlocal=performance.getEntriesByType("resource").filter(x=>!x.name.startsWith("file:")&&!x.name.startsWith(location.origin+"/")&&!x.name.startsWith("data:"));check(nonlocal.length===0,"no nonlocal resource entries");window.qaResult={pass:true,checks,viewport:innerWidth,runtimeErrors,nonlocal:nonlocal.map(x=>x.name)};
  result.textContent="LOCAL BROWSER QA · "+checks.length+" checks passed · "+innerWidth+"px viewport · 20 archived cases";
  const json=document.createElement("script");json.id="qa-result";json.type="application/json";json.textContent=JSON.stringify(window.qaResult);document.body.append(json);
 }catch(e){result.textContent="LOCAL BROWSER QA FAILED · "+e.message;window.qaResult={pass:false,checks,error:e.message};fail(e)}
}
try{assert(boot.schema==="mirror-phantom-6c-replay/1.0"&&boot.adaptation==="HOLD"&&boot.index.length===20,"Archive index");liveReset();loadCase(boot.initial.id);window.labState=()=>({mode,liveRunning,replayRunning,sample:liveSample,liveFrames:simulation.history.length,archiveId:archive?.id,replayIndex,config:simulation.c});requestAnimationFrame(tick);const query=new URLSearchParams(location.search);if(query.get("qualification")==="1")selfCheck();else if(query.has("preview")){const view=query.get("preview");if(view==="live"){for(let k=0;k<450;k++)liveSample=simulation.step();paint()}else if(view==="replay"){panel("replay");replayIndex=400;$("replayTruth").checked=true;paint()}else if(view==="math"||view==="research")panel(view);if(query.get("focus")==="charts")requestAnimationFrame(()=>document.querySelector("#"+mode+" .charts")?.scrollIntoView())}}catch(e){fail(e)}
})();


