/* Phase 6C independent educational 2R rigid plant. No active adaptation or external control. */
(function(root){
"use strict";
const DT=.005,L=[.20,.16],MASS=[.24,.18],DAMP=[.015,.012],G=9.81,MAX_HISTORY=2401;
const norm=v=>Math.max(...v.map(Math.abs)),dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0),mul=(A,v)=>A.map(r=>dot(r,v)),
 add=(a,b)=>a.map((v,i)=>v+b[i]),sub=(a,b)=>a.map((v,i)=>v-b[i]),scale=(a,k)=>a.map(v=>k*v);
const clamp=(x,l,h)=>Math.max(l,Math.min(h,x)),validVec=(a,n)=>Array.isArray(a)&&a.length===n&&a.every(Number.isFinite);
function terms(q,v,payload=0,extra=0,g=G){
 const [l1,l2]=L,[m1,m2]=MASS,r1=l1/2,r2=l2/2,I1=m1*l1*l1/12,I2=m2*l2*l2/12;
 const B=m2*l1*r2+payload*l1*l2,D=I2+m2*r2*r2+payload*l2*l2,
 A=I1+I2+m1*r1*r1+m2*(l1*l1+r2*r2)+payload*(l1*l1+l2*l2);
 const c=Math.cos(q[1]),s=Math.sin(q[1]),a=q[0]+q[1],m=[[A+2*B*c,D+B*c],[D+B*c,D]];
 const x=(m1*r1+(m2+payload)*l1),y=m2*r2+payload*l2,grav=[g*(x*Math.cos(q[0])+y*Math.cos(a)),g*y*Math.cos(a)];
 const coriolis=[-B*s*(2*v[0]*v[1]+v[1]*v[1]),B*s*v[0]*v[0]],damping=v.map((w,j)=>(DAMP[j]+extra)*w);
 const grad=[-grav[0],-B*s*(v[0]*v[0]+v[0]*v[1])-grav[1]];
 const J=[[-l1*Math.sin(q[0])-l2*Math.sin(a),-l2*Math.sin(a)],[l1*Math.cos(q[0])+l2*Math.cos(a),l2*Math.cos(a)]];
 return {M:m,bias:add(add(coriolis,grav),damping),grad,J,grav,coriolis,potential:g*(x*Math.sin(q[0])+y*Math.sin(a)),damping};
}
function jointForce(J,F){return[J[0][0]*F[0]+J[1][0]*F[1],J[0][1]*F[0]+J[1][1]*F[1]]}
function solve(M,b){const d=M[0][0]*M[1][1]-M[0][1]*M[1][0];if(!(d>0))throw Error("Inertia not positive definite");return[(M[1][1]*b[0]-M[0][1]*b[1])/d,(M[0][0]*b[1]-M[1][0]*b[0])/d]}
function acceleration(q,v,torque,F,payload=0,extra=0,g=G){
 const a=terms(q,v,payload,extra,g);return solve(a.M,sub(add(torque,jointForce(a.J,F)),a.bias));
}
function rk4(y,t,h,derivative){const a=derivative(y,t),b=derivative(add(y,scale(a,h/2)),t+h/2),c=derivative(add(y,scale(b,h/2)),t+h/2),d=derivative(add(y,scale(c,h)),t+h);return add(y,scale(add(add(a,scale(b,2)),add(scale(c,2),d)),h/6))}
const DEFAULT={a1:.34,a2:.48,frequency:.45,payload:0,friction:0,force:.32,direction:90,pattern:"sustained",noise:.25,fault:"none",biasBound:.20,alpha:.10};
const ranges={a1:[0,.7],a2:[0,.9],frequency:[.1,1],payload:[0,.2],friction:[0,.08],force:[0,.6],direction:[-180,180],noise:[0,1],biasBound:[0,.3],alpha:[.01,.3]};
const selections={pattern:["sustained","pulse","rotating"],fault:["none","encoder_bias","torque_bias","dropout","common_force","disagree"]};
function config(raw={}){const c={...DEFAULT,...raw};
 for(const [k,[lo,hi]] of Object.entries(ranges))if(!Number.isFinite(c[k])||c[k]<lo||c[k]>hi)throw Error("Config "+k);
 for(const [k,values] of Object.entries(selections))if(!values.includes(c[k]))throw Error("Config "+k);
 return Object.freeze(c);
}
function desired(t,c){const w=2*Math.PI*c.frequency,z=w*t;return {q:[-1.15+c.a1*Math.sin(z),.55+c.a2*Math.sin(z+.7)],v:[w*c.a1*Math.cos(z),w*c.a2*Math.cos(z+.7)],a:[-w*w*c.a1*Math.sin(z),-w*w*c.a2*Math.sin(z+.7)]}}
function external(t,c){const ramp=clamp((t-1)/.15,0,1),out=c.pattern==="pulse"?clamp((2.1-t)/.15,0,1):1,a=c.direction*Math.PI/180+(c.pattern==="rotating"?6*(Math.max(0,t-1)):0),m=c.force*ramp*out;return[m*Math.cos(a),m*Math.sin(a)]}
function motor(q,v,t,c){const r=desired(t,c),m=terms(q,v),a=r.a.map((x,j)=>x+32*(r.q[j]-q[j])+9*(r.v[j]-v[j]));
 return add(mul(m.M,a),m.bias).map(x=>clamp(x,-2.5,2.5));
}
function plantDerivative(y,t,c){const q=y.slice(0,2),v=y.slice(2),tau=motor(q,v,t,c);return [...v,...acceleration(q,v,tau,external(t,c),c.payload,c.friction)]}
function gmoNext(r,p0,p1,u0,u1,h,gain=10){const b=gain*h/2;return r.map((x,j)=>((1-b)*x+gain*(p1[j]-p0[j]-h*(u1[j]+u0[j])/2))/(1+b))}
function reference(q,z1,z2,beta,qError=.0004,eps=.004){
 if(!validVec(q,2)||!validVec(z1,2)||!validVec(z2,2)||!Number.isFinite(beta)||beta<0)return null;
 const f=[];
 for(let j=0;j<2;j++){const lo=Math.max(z1[j]-eps,z2[j]-eps),hi=Math.min(z1[j]+eps,z2[j]+eps);
  if(lo>hi)return null;const a=Math.max(-.6,lo-beta),b=Math.min(.6,hi+beta);if(a>b)return null;f.push([a,b]);
 }
 const J=terms(q,[0,0]).J, err=[(L[0]+2*L[1])*qError,2*L[1]*qError],interval=[];
 for(let j=0;j<2;j++){
  let lo=0,hi=0;for(let i=0;i<2;i++){
   const x=J[i][j],y=err[j],c=[(x-y)*f[i][0],(x-y)*f[i][1],(x+y)*f[i][0],(x+y)*f[i][1]];lo+=Math.min(...c);hi+=Math.max(...c);
  } interval.push([lo,hi]);
 }
 return {interval,lower:Math.max(...interval.map(([l,h])=>Math.max(0,l,-h))),upper:Math.max(...interval.flat().map(Math.abs)),force:f};
}
class Observer{
 constructor(c){this.c=c;this.clear()}
 clear(){this.last=null;this.r=[0,0];this.r15=[0,0];this.window=[];this.center=[0,0]}
 step(m){
  if(!m||!validVec(m.q,2)||!validVec(m.v,2)||!validVec(m.tau,2)||!Number.isFinite(m.t)){this.clear();return null}
  const a=terms(m.q,m.v),p=mul(a.M,m.v),u=sub(add(m.tau,a.grad),a.damping);
  const ref=reference(m.q,m.f1,m.f2,this.c.biasBound);
  if(!this.last||Math.abs(m.t-this.last.t-DT)>1e-8){this.clear();this.last={t:m.t,p,u};this.window=[{p,u,t:m.t}];return {r:null,r15:null,box:null,adaptive:null,center:[0,0],fixed:null,budget:null,premise:null,ref,publicWarning:null}}
  this.r=gmoNext(this.r,this.last.p,p,this.last.u,u,DT);this.r15=gmoNext(this.r15,this.last.p,p,this.last.u,u,DT,15);
  this.last={t:m.t,p,u};this.window.push(this.last);if(this.window.length>41)this.window.shift();
  let box=null;if(this.window.length===41){const integ=[0,0];for(let k=1;k<41;k++)for(let j=0;j<2;j++)integ[j]+=DT*(this.window[k-1].u[j]+this.window[k].u[j])/2;box=scale(sub(sub(p,this.window[0].p),integ),1/(40*DT))}
  // Post-update EWMA demonstrator: adaptive warning baseline only, never changes dynamics.
  this.center=add(scale(this.center,1-this.c.alpha),scale(this.r,this.c.alpha));
  const adaptive=sub(this.r,this.center),fixed=norm(this.r)>.02;
  let publicBudget=null,premise=null,publicWarning=fixed,error=null;
  if(ref){error=Math.max(...ref.interval.map(([l,h],j)=>Math.max(Math.abs(this.r[j]-l),Math.abs(this.r[j]-h))));
   publicBudget=ref.lower-error-.02-.001;premise=ref.lower>=.06&&error<=.015;
   // Same-sample fallback. A nonnegative budget implies fixed warning mathematically.
   if(publicBudget>=0){const z=norm(this.center),spend=z===0?0:Math.min(1,publicBudget/z);publicWarning=norm(sub(this.r,scale(this.center,spend)))>.02}
  }
  return {r:[...this.r],r15:[...this.r15],box,adaptive,center:[...this.center],fixed,adaptiveWarning:norm(adaptive)>.02,publicWarning,publicBudget,budget:publicBudget,premise,ref,error};
 }
}
function random(seed){let a=seed>>>0;return()=>{a=(1664525*a+1013904223)>>>0;return a/4294967296}}
class Simulation{
 constructor(raw={},seed=6801){this.c=config(raw);this.rng=random(seed);const t=desired(0,this.c);this.y=[...t.q,...t.v];this.index=0;this.observer=new Observer(this.c);this.history=[];this.failed=false}
 sample(){
  const t=this.index*DT,q=this.y.slice(0,2),v=this.y.slice(2),tau=motor(q,v,t,this.c),F=external(t,this.c),fault=this.c.fault,active=t>=1.5,noise=b=>(2*this.rng()-1)*b*this.c.noise;
  const qM=q.map(x=>x+noise(.0004)+(active&&fault==="encoder_bias"?.025:0)),vM=v.map(x=>x+noise(.003)),tauM=tau.map(x=>x+noise(.001)+(active&&fault==="torque_bias"?.03:0)),
    b=active&&fault==="common_force"?[.16,.12]:[0,0],f1=F.map((x,j)=>x+b[j]+noise(.004)+(active&&fault==="disagree"&&j===0?.07:0)),f2=F.map((x,j)=>x+b[j]+noise(.004));
  const dropout=fault==="dropout"&&t>=2&&t<2.4,measured=dropout?null:{t,q:qM,v:vM,tau:tauM,f1,f2};
  const obs=this.observer.step(measured);
  const out={t,q,desired:desired(t,this.c).q,tau,force:F,truth:jointForce(terms(q,v).J,F),measured,obs,dropout,contractViolation:active&&(fault==="encoder_bias"||fault==="disagree"||(fault==="common_force"&&norm(b)>this.c.biasBound))};
  this.history.push(out);if(this.history.length>MAX_HISTORY)this.history.shift();return out;
 }
 step(){if(this.failed)throw Error("Reset required");if(this.index>0){this.y=rk4(this.y,(this.index-1)*DT,DT,(x,t)=>plantDerivative(x,t,this.c));if(!this.y.every(Number.isFinite)||norm(this.y)>100){this.failed=true;throw Error("Numerical envelope exceeded; reset")}}const s=this.sample();this.index++;return s}
}
function ewma(A,alpha,h,steps=80){const rows=[];let z=0;for(let k=0;k<=steps;k++){if(k>0)z=(1-alpha)*z+alpha*A;rows.push({k,center:z,score:Math.abs(A-z),fixed:Math.abs(A)>h,adaptive:Math.abs(A-z)>h})}return rows}
function ambiguity(m,beta,l=L){const d=m*G,forceA=-d/2,forceB=d/2,holding=[.729864-forceA*(l[0]+l[1]),.141264-forceA*l[1]];return{mass:m,deltaForce:d,A:{force:forceA,bias:-forceA,reading:0},B:{force:forceB,bias:-forceB,reading:0},holding,compatible:Math.abs(forceA)<=beta}}
const api={DT,L,DEFAULT,MAX_HISTORY,config,terms,acceleration,rk4,desired,external,motor,plantDerivative,gmoNext,jointForce,reference,Observer,Simulation,ewma,ambiguity,norm};root.MP6C=api;if(typeof module!=="undefined")module.exports=api;
})(globalThis);
