/* Procedural 3D software renderer, projected onto Canvas2D. No assets, WebGL or CAD claims. */
(function(root){
"use strict";
const plus=(a,b)=>a.map((x,i)=>x+b[i]),minus=(a,b)=>a.map((x,i)=>x-b[i]),times=(a,k)=>a.map(x=>x*k),dot=(a,b)=>a.reduce((s,x,i)=>s+x*b[i],0),
 cross=(a,b)=>[a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]],unit=a=>times(a,1/(Math.hypot(...a)||1));
function points(q,l){let a=0,p=[0,0,0],out=[p];for(let i=0;i<q.length;i++){a+=q[i];p=plus(p,[l[i]*Math.cos(a),l[i]*Math.sin(a),0]);out.push(p)}return out}
function camera(az=32,el=19,zoom=1){const a=az*Math.PI/180,e=el*Math.PI/180,target=[.03,-.13,0],distance=1.28/zoom,
 eye=plus(target,[distance*Math.sin(a)*Math.cos(e),distance*Math.sin(e),distance*Math.cos(a)*Math.cos(e)]),forward=unit(minus(target,eye)),right=unit(cross(forward,[0,1,0])),up=unit(cross(right,forward));return{eye,forward,right,up}}
function project(p,c,w,h){const d=minus(p,c.eye),z=dot(d,c.forward),k=Math.min(w,h)*1.55/Math.max(.08,z);return[x(w,dot(d,c.right)*k),h*.48-dot(d,c.up)*k,z]}
const x=(w,v)=>w/2+v;
function prism(a,b,wide,thick,color){const v=unit(minus(b,a)),s=unit(cross([0,0,1],v)),z=[0,0,1],out=[];
 for(const p of [a,b])for(const [i,j] of [[-1,-1],[1,-1],[1,1],[-1,1]])out.push(plus(plus(p,times(s,i*wide/2)),times(z,j*thick/2)));
 return faces(out,[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],color);
}
function cuboid(center,size,color){const v=[];for(const k of [-1,1])for(const [i,j] of [[-1,-1],[1,-1],[1,1],[-1,1]])v.push(plus(center,[i*size[0]/2,j*size[1]/2,k*size[2]/2]));return faces(v,[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]],color)}
function cylinder(p,r,zwidth,color){const n=18,vertices=[];for(const z of [-zwidth/2,zwidth/2])for(let j=0;j<n;j++){const a=2*Math.PI*j/n;vertices.push(plus(p,[r*Math.cos(a),r*Math.sin(a),z]))}
 const idx=[Array.from({length:n},(_,i)=>n-1-i),Array.from({length:n},(_,i)=>n+i)];
 for(let j=0;j<n;j++)idx.push([j,(j+1)%n,(j+1)%n+n,j+n]);return faces(vertices,idx,color)}
function faces(v,indices,color){return indices.map(i=>({p:i.map(j=>v[j]),color}))}
function shade(rgb,f){return "rgb("+rgb.map(x=>Math.max(0,Math.min(255,Math.round(x*f)))).join(",")+")"}
function surface(canvas){
 const w=Math.max(1,canvas.clientWidth),h=Math.max(1,canvas.clientHeight);
 const scale=Math.min(2,root.devicePixelRatio||1,2048/w,2048/h);
 const pixelsWide=Math.max(1,Math.floor(w*scale)),pixelsHigh=Math.max(1,Math.floor(h*scale));
 if(canvas.width!==pixelsWide||canvas.height!==pixelsHigh){canvas.width=pixelsWide;canvas.height=pixelsHigh}
 const ctx=canvas.getContext("2d");
 if(!ctx)throw Error("Canvas 2D unavailable");
 ctx.setTransform(pixelsWide/w,0,0,pixelsHigh/h,0,0);
 return{ctx,w,h};
}
function draw(canvas,q,lengths,options={}){
 const {ctx,w,h}=surface(canvas);
 ctx.fillStyle="#101e32";ctx.fillRect(0,0,w,h);
 const floor=-Math.max(.46,lengths.reduce((a,b)=>a+b,0)+.075),c=camera(options.az,options.el,options.zoom),P=p=>project(p,c,w,h),line=(a,b,color,thickness=1)=>{const A=P(a),B=P(b);ctx.strokeStyle=color;ctx.lineWidth=thickness;ctx.beginPath();ctx.moveTo(A[0],A[1]);ctx.lineTo(B[0],B[1]);ctx.stroke()};
 // Floor plane and axes use actual 3D coordinates.
 for(let i=-5;i<=5;i++){line([i*.10,floor,-.5],[i*.10,floor,.5],"#2b4055");line([-.5,floor,i*.10],[.5,floor,i*.10],"#2b4055")}
 const o=[-.39,floor,.28];line(o,plus(o,[.1,0,0]),"#eb9980",2);line(o,plus(o,[0,.1,0]),"#73dcd2",2);line(o,plus(o,[0,0,.1]),"#74a8f9",2);
 for(const [v,label,col] of [[[.13,0,0],"X","#eb9980"],[[0,.13,0],"Y","#73dcd2"],[[0,0,.13],"Z","#74a8f9"]]){const p=P(plus(o,v));ctx.fillStyle=col;ctx.font="11px system-ui";ctx.fillText(label,p[0],p[1])}
 const all=[...cuboid([0,floor+.028,-.10],[.22,.045,.22],[71,92,112]),...cuboid([0,floor/2,-.12],[.085,-floor-.04,.09],[82,105,129]),...cuboid([0,0,-.072],[.10,.10,.10],[104,129,151])];
 if(q&&q.length===lengths.length){const ps=points(q,lengths);
  for(let j=0;j<lengths.length;j++){all.push(...prism(ps[j],ps[j+1],.052,.045,[106,163,208]),...prism(plus(ps[j],[0,0,.027]),plus(ps[j+1],[0,0,.027]),.025,.012,[170,205,226]))}
  for(let i=0;i<ps.length;i++){const r=i===0?.044:i===ps.length-1?.024:.035;all.push(...cylinder(ps[i],r,.079,[44,70,96]),...cylinder(plus(ps[i],[0,0,.044]),r*.68,.014,[75,213,194]),...cylinder(plus(ps[i],[0,0,.056]),r*.22,.012,[30,65,88]))}
  if(options.payload>0){const a=.027+.021*Math.sqrt(options.payload/.2);all.push(...cuboid(plus(ps.at(-1),[0,-a*.55,0]),[a,a,a],[235,170,90]))}
  const dark=ctx;
  const light=unit([.5,.8,1]);
  const polys=all.map(f=>{const pp=f.p.map(P),z=pp.reduce((a,p)=>a+p[2],0)/pp.length,n=unit(cross(minus(f.p[1],f.p[0]),minus(f.p[2],f.p[0])));return{...f,pp,z,n}}).sort((a,b)=>b.z-a.z);
  for(const f of polys){if(f.pp.some(p=>p[2]<=.08))continue;const lighting=.65+.42*Math.max(0,dot(f.n,light));dark.fillStyle=shade(f.color,lighting);dark.strokeStyle="rgba(11,27,42,.22)";dark.lineWidth=.6;dark.beginPath();f.pp.forEach((p,i)=>i?dark.lineTo(p[0],p[1]):dark.moveTo(p[0],p[1]));dark.closePath();dark.fill();dark.stroke()}
  if(options.force&&Math.hypot(...options.force)>1e-5){const a=ps.at(-1),b=plus(a,[options.force[0]*.22,options.force[1]*.22,0]),A=P(a),B=P(b),ang=Math.atan2(B[1]-A[1],B[0]-A[0]);line(a,b,"#f6ad69",3);dark.fillStyle="#f6ad69";dark.beginPath();dark.moveTo(B[0],B[1]);for(const k of [-.55,.55])dark.lineTo(B[0]-12*Math.cos(ang+k),B[1]-12*Math.sin(ang+k));dark.closePath();dark.fill();dark.font="12px system-ui";dark.fillText("F  "+Math.hypot(...options.force).toFixed(2)+" N",B[0]+8,B[1]-8)}
 } else {ctx.fillStyle="#d6e4ee";ctx.font="14px system-ui";ctx.fillText("Pose unavailable",w/2-60,h/2)}
}
const api={points,camera,project,draw,surface};root.MPView=api;if(typeof module!=="undefined")module.exports=api;
})(globalThis);
