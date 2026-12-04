'use strict';
// SURGlove tactile: hand pose (coil lock-in + grid fit) and fingertip force (coil removal, chip map, force MLP) in the
// browser, straight from the glove over Web Bluetooth. Ports of grasp_view.py / two_finger_live.py / plp_live.py.
const hand = window.gloveModel, tm = window.tactileModel;
const ui = Object.fromEntries(['hand','fx','full','status','connect','zero','pose0','forces'].map(id=>[id, document.getElementById(id)]));
const uuid = n => 'a5a5000'+n+'-0c0f-4fee-9a5a-5f2e9c1e0d01';
const NAMES = ['엄지','검지','중지','약지','새끼'];
let connected = false;
const rad = Math.PI/180;
const dot = (a,b) => a.reduce((s,x,i)=>s+x*b[i],0);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const mul = ([a,b,c,d],[e,f,g,h]) => [a*e-b*f-c*g-d*h,a*f+b*e+c*h-d*g,a*g-b*h+c*e+d*f,a*h+b*g-c*f+d*e];
const inverse = ([w,x,y,z])=>[w,-x,-y,-z];
const rotate = (q,v)=>mul(mul(q,[0,...v]),inverse(q)).slice(1);
const f32 = s => { const b=atob(s), u=new Uint8Array(b.length); for(let i=0;i<b.length;i++) u[i]=b.charCodeAt(i); return new Float32Array(u.buffer); };
// status line shows only the link state
// status line shows the link state; a short reason only when the device chooser could not open
let why='';
const message = () => { const t = connected ? 'Connected' : 'Disconnected'+(why?' · '+why:''); if (ui.status.textContent !== t) ui.status.textContent = t; };

// ---------------------------------------------------------------- model data
const POSE = tm.pose.map(p=>({...p, field:f32(p.field)}));
const NETS = tm.force.nets.map(n=>n.map(l=>({rows:l.rows, cols:l.cols, W:f32(l.W), b:f32(l.b)})));
const FX = {mx:tm.force.mx, sx:tm.force.sx, my:tm.force.my, sy:tm.force.sy};
const mat3 = (m,v,o=0)=>[m[o]*v[0]+m[o+1]*v[1]+m[o+2]*v[2], m[o+3]*v[0]+m[o+4]*v[1]+m[o+5]*v[2], m[o+6]*v[0]+m[o+7]*v[1]+m[o+8]*v[2]];

// ---------------------------------------------------------------- least squares on [1, line, I]
function currentCoef(rows) {           // rows: [{B:Float64Array(18), I}] -> coefficient on I per channel, or null
  const n=rows.length; if(n<8) return null;
  let mi=0; for(const r of rows) mi+=r.I; mi/=n;
  let vi=0; for(const r of rows) vi+=(r.I-mi)**2;
  if(vi<1e-4*n) return null;           // coil off
  const X=rows.map((r,k)=>[1, n>1?-1+2*k/(n-1):0, r.I]);
  const A=[[0,0,0],[0,0,0],[0,0,0]];
  for(const x of X) for(let i=0;i<3;i++) for(let j=0;j<3;j++) A[i][j]+=x[i]*x[j];
  const inv=inv3(A); if(!inv) return null;
  const out=new Float64Array(18);
  for(let c=0;c<18;c++){
    const y=[0,0,0];
    for(let k=0;k<n;k++){ const v=rows[k].B[c]; y[0]+=X[k][0]*v; y[1]+=X[k][1]*v; y[2]+=X[k][2]*v; }
    out[c]=inv[2][0]*y[0]+inv[2][1]*y[1]+inv[2][2]*y[2];
  }
  return out;
}
function inv3(m){
  const [a,b,c]=m[0],[d,e,f]=m[1],[g,h,i]=m[2];
  const A=e*i-f*h,B=-(d*i-f*g),C=d*h-e*g, det=a*A+b*B+c*C;
  if(Math.abs(det)<1e-12) return null;
  return [[A/det,-(b*i-c*h)/det,(b*f-c*e)/det],[B/det,(a*i-c*g)/det,-(a*f-c*d)/det],[C/det,-(a*h-b*g)/det,(a*e-b*d)/det]];
}

// ---------------------------------------------------------------- pose (grid fit of the coil field)
const SIG_FIELD=0.02, SIG_STEP=25, POSE_WIN=15;
function fitPose(f, coef, ok, prev) {
  const P=POSE[f], meas=[];
  for(let s=0;s<6;s++) if(ok[s]) meas.push([s, mat3(tm.toSolver[f][s], [coef[s*3],coef[s*3+1],coef[s*3+2]])]);
  if(meas.length<2) return null;
  const mean=[0,1,2].map(i=>meas.reduce((t,m)=>t+m[1][i],0)/meas.length);
  const n2=dot(mean,mean); if(n2<1e-6) return null;
  const N=P.na*P.nb, cost=new Float64Array(N), err=new Float64Array(N);
  let best=0;
  for(let k=0;k<N;k++){
    let e=0; const o=k*18;
    for(const [s,b] of meas){ const j=o+s*3; e+=(b[0]-P.field[j])**2+(b[1]-P.field[j+1])**2+(b[2]-P.field[j+2])**2; }
    e/=meas.length*n2; err[k]=e;
    let c=e/(SIG_FIELD*SIG_FIELD);
    if(prev){ const qa=P.a0+P.step*Math.floor(k/P.nb), qb=P.b0+P.step*(k%P.nb); c+=((qa-prev[0])**2+(qb-prev[1])**2)/(SIG_STEP*SIG_STEP); }
    cost[k]=c; if(c<cost[best]) best=k;
  }
  const ia=Math.floor(best/P.nb), ib=best%P.nb;
  const para=(m,c0,p)=>{ const d=m-2*c0+p; return d>1e-12?Math.max(-.5,Math.min(.5,.5*(m-p)/d)):0; };
  const da=(ia>0&&ia<P.na-1)?para(cost[best-P.nb],cost[best],cost[best+P.nb]):0;
  const db=(ib>0&&ib<P.nb-1)?para(cost[best-1],cost[best],cost[best+1]):0;
  const a=P.a0+P.step*(ia+da), b=P.b0+P.step*(ib+db);
  return {q:[a,b,P.couple*b,0], fit:Math.sqrt(err[best])};
}

// ---------------------------------------------------------------- force decoder
const silu=x=>x/(1+Math.exp(-x));
function net(x){                       // x (36) raw -> 8 outputs (ensemble mean)
  const z=x.map((v,i)=>(v-FX.mx[i])/FX.sx[i]), out=new Float64Array(8);
  for(const layers of NETS){
    let h=z;
    layers.forEach((L,li)=>{
      const o=new Float64Array(L.rows);
      for(let r=0;r<L.rows;r++){ let s=L.b[r]; const off=r*L.cols; for(let c=0;c<L.cols;c++) s+=L.W[off+c]*h[c]; o[r]=li<3?silu(s):s; }
      h=o;
    });
    for(let i=0;i<8;i++) out[i]+=h[i]/NETS.length;
  }
  return Array.from(out,(v,i)=>v*FX.sy[i]+FX.my[i]);
}
class RefLatch {                       // plp_live.RefLatch (shear reference)
  constructor(){ this.ref=null; this.Fmax=0; this.frozen=false; this.cnt=0; this.hist=[]; }
  orth(dB){ const d=dB.map((v,i)=>v-this.hist[0].dB[i]); const nb=Math.hypot(...dB)+1e-6; const u=dB.map(v=>v/nb); const p=dot(d,u);
    return Math.hypot(...d.map((v,i)=>v-p*u[i]))/nb; }
  step(dB,F0,now){
    this.hist.push({t:now,F:F0,dB:dB.slice()});
    while(this.hist.length&&now-this.hist[0].t>0.5) this.hist.shift();
    let rising=this.hist.length>1&&F0-Math.min(...this.hist.map(h=>h.F))>0.5;
    if(this.frozen&&rising&&this.orth(dB)>0.02) rising=false;
    const reset=this.ref===null||F0<1||F0<0.6*this.Fmax;
    if(reset||rising||F0>this.Fmax+1+0.1*this.Fmax){ this.ref=dB.slice(); this.Fmax=reset?F0:Math.max(this.Fmax,F0); this.frozen=false; this.cnt=0; }
    else if(!this.frozen){
      this.cnt=(this.orth(dB)>0.010&&F0>=3)?this.cnt+1:0;
      if(this.cnt>=1){ this.frozen=true; this.ref=this.hist[0].dB.slice(); } else this.ref=dB.slice();
    }
    return this.ref;
  }
}
const IDLE_UT=4;
// contact on / off: force N and field change uT (raised: a released pad kept reading ~0.6 N while the silicone recovered)
const F_ON=1.5, F_OFF=1.2, B_ON=10, B_OFF=6;
class Finger {
  constructor(f){ this.f=f; this.board=4-f; this.coil=[]; this.tick=0; this.da=new Float64Array(18); this.clean=[];
    this.base=null; this.latch=new RefLatch(); this.y=null; this.contact=false; this.cframes=0;
    this.out={F:0,Fu:0,Fv:0,u:0,v:0,contact:false}; this.pose=null; this.fit=NaN; this.poseBuf=[]; this.lastForce=0; }
  push(t,B,I,ok){
    this.poseBuf.push({B,I,ok}); if(this.poseBuf.length>POSE_WIN) this.poseBuf.shift();
    this.coil.push({B,I}); if(this.coil.length>60) this.coil.shift();
    if(this.tick++%3===0){ const c=currentCoef(this.coil); if(c) this.da=c; }
    const y=new Float64Array(18), M=tm.chip[this.f];
    for(let s=0;s<6;s++){ const r=[0,1,2].map(i=>B[s*3+i]-this.da[s*3+i]*I); y.set(mat3(M,r,s*9),s*3); }
    this.clean.push({t,y}); if(this.clean.length>400) this.clean.shift();
  }
  zero(){ const fr=this.clean.slice(-40); if(!fr.length) return; this.base=new Float64Array(18);
    for(const c of fr) for(let i=0;i<18;i++) this.base[i]+=c.y[i]/fr.length; this.contact=false; this.cframes=0; this.y=null; this.latch=new RefLatch(); }
  trim(dB){                            // remove the field change common to the six chips (earth field, hand turning)
    const tb=tm.toBoard[this.f], tmo=tm.toModel[this.f], board=[];
    for(let s=0;s<6;s++) board.push(mat3(tb,[dB[s*3],dB[s*3+1],dB[s*3+2]],s*9));
    const common=[0,1,2].map(i=>{ const v=board.map(b=>b[i]).sort((a,b)=>a-b); return (v[1]+v[2]+v[3]+v[4])/4; });
    const out=dB.slice(); for(let s=0;s<6;s++){ const c=mat3(tmo,common,s*9); for(let i=0;i<3;i++) out[s*3+i]-=c[i]; }
    return out;
  }
  force(now){
    if(!this.base||!this.clean.length) return;
    const tEnd=this.clean[this.clean.length-1].t, win=this.clean.filter(c=>tEnd-c.t<=0.05);
    const dB=new Array(18).fill(0);
    for(const c of win) for(let i=0;i<18;i++) dB[i]+=(c.y[i]-this.base[i])/win.length;
    const fdb=this.trim(dB), n=Math.hypot(...fdb);
    if(!this.contact&&n<IDLE_UT){
      for(let i=0;i<18;i++) this.base[i]+=0.02*dB[i];
      this.cframes=0; this.y=null; this.out={F:0,Fu:0,Fv:0,u:this.out.u,v:this.out.v,contact:false,field:n}; return;
    }
    const F0=net([...fdb,...new Array(18).fill(0)])[5];
    const ref=this.latch.step(fdb,F0,now);
    const y=net([...fdb,...fdb.map((v,i)=>v-ref[i])]);
    this.y=this.y?this.y.map((v,i)=>0.65*v+0.35*y[i]):y;
    const F=Math.max(this.y[5],0);
    const ok=F>=(this.contact?F_OFF:F_ON)&&n>=(this.contact?B_OFF:B_ON);
    if(this.contact&&!ok) this.recover=true;                // just released: what is left is silicone recovery
    if(this.recover){
      if(F>=F_ON+0.5&&n>=B_ON) this.recover=false;         // pressed again
      else {
        for(let i=0;i<18;i++) this.base[i]+=0.15*dB[i];      // zero follows the recovering pad quickly
        if(n<IDLE_UT) this.recover=false;
        this.contact=false; this.cframes=0; this.y=null; this.latch=new RefLatch();
        this.out={F:0,Fu:0,Fv:0,u:this.out.u,v:this.out.v,contact:false,field:n}; return;
      }
    }
    this.cframes=ok?this.cframes+1:0;
    this.contact=ok&&(this.contact||this.cframes>=3);
    this.out=this.contact?{F,Fu:this.y[6],Fv:this.y[7],u:this.y[0],v:this.y[1],uz:this.y[4],contact:true,field:n}
                         :{F:0,Fu:0,Fv:0,u:this.y[0],v:this.y[1],contact:false,field:n};
  }
}
const fingers=[0,1,2,3,4].map(f=>new Finger(f));

// ---------------------------------------------------------------- frames
let attitude=[1,0,0,0], neutral=[1,0,0,0], timestamp, lastFrame=0, lastPose=0, started=0, zeroed=false;
let poseZero=Array.from({length:5},()=>[0,0,0,0]), shown=Array.from({length:5},()=>[0,0,0,0]);
try { const s=JSON.parse(localStorage.getItem('surglove-tactile-ref')); if(s){ poseZero=s.poseZero; neutral=s.neutral; } } catch {}
function orientation(frame,time){
  const previous=timestamp; timestamp=time; if(previous===undefined) return;
  const dt=Math.min(.05,((time-previous)>>>0)/1e6);
  const a=[12,14,16].map(i=>frame.getInt16(i,true)), g=[18,20,22].map(i=>frame.getInt16(i,true)*rad/16.4);
  const norm=Math.hypot(...a);
  if(norm>1600&&norm<2500){ const c=cross(a.map(x=>x/norm),rotate(inverse(attitude),[0,0,1])); g.forEach((_,i)=>g[i]+=1.6*c[i]); }
  const ch=mul(attitude,[0,...g]), next=attitude.map((x,i)=>x+ch[i]*dt/2); attitude=next.map(x=>x/Math.hypot(...next));
}
function receive(frame){
  if(frame.byteLength!==204||frame.getUint8(0)!==0xa6){ message('BLE 프레임 크기 오류 · '+frame.byteLength+' / 204 bytes'); return; }
  const tus=frame.getUint32(2,true), t=performance.now()/1000;
  orientation(frame,tus);
  const I=frame.getInt16(10,true)/1000;
  for(const fg of fingers){
    const B=new Float64Array(18), ok=[true,true,true,true,true,true];
    for(let s=0;s<6;s++) for(let i=0;i<3;i++){
      const v=frame.getInt16(24+((fg.board*6+s)*3+i)*2,true);
      if(v===32767){ ok[s]=false; B[s*3+i]=0; } else B[s*3+i]=((v<<4)+8)/tm.cntPerUt;
    }
    fg.push(t,B,I,ok);
  }
  lastFrame=performance.now();
  if(!started) started=lastFrame;
  if(!zeroed&&lastFrame-started>2000){ fingers.forEach(f=>f.zero()); zeroed=true; ui.zero.disabled=false; ui.pose0.disabled=false; }
}
function compute(){
  const now=performance.now()/1000;
  if(lastFrame&&performance.now()-lastPose>=33){
    lastPose=performance.now();
    let n=0;
    for(const fg of fingers){
      const buf=fg.poseBuf; if(buf.length<POSE_WIN) continue;
      const ok=[0,1,2,3,4,5].map(s=>buf.every(r=>r.ok[s]));
      const raw=currentCoef(buf.map(r=>({B:r.B,I:r.I}))); if(!raw) continue;
      const r=fitPose(fg.f,raw,ok,fg.pose);
      if(!r) continue;
      fg.fit=r.fit; n++;
      if(r.fit<=0.5) fg.pose=fg.pose?fg.pose.map((v,i)=>0.5*r.q[i]+0.5*v):r.q;
    }
    if(zeroed) for(const fg of fingers) fg.force(now);
    if(lastFrame) message(n?'연결됨 · 자세·힘 추정 중':'연결됨 · 코일 신호 대기 중');
  }
}

// ---------------------------------------------------------------- BLE
let device, command, heartbeat, session=0;
function connection(state,text){
  connected=state; ui.connect.disabled=false; ui.connect.textContent=state?'연결 해제':'장갑 연결'; message(text);
  if(!state){ clearInterval(heartbeat); lastFrame=0; started=0; zeroed=false; timestamp=undefined; ui.zero.disabled=true; ui.pose0.disabled=true; }
}
// Android app (WebView) bridge, as in the earlier viewer: the app does the BLE link and hands frames over
window.androidStatus=(state)=>connection(state);
window.androidFrame=(b64)=>receive(new DataView(Uint8Array.from(atob(b64),c=>c.charCodeAt(0)).buffer));
async function connect(){
  if(window.AndroidGlove){ if(connected) window.AndroidGlove.disconnect(); else window.AndroidGlove.connect(); return; }
  if(connected){ device.gatt.disconnect(); return; }
  why='';
  if(!navigator.bluetooth){
    const ios=/iPhone|iPad/.test(navigator.userAgent), inapp=/KAKAOTALK|NAVER|Instagram|FBAN|Line//i.test(navigator.userAgent);
    why=ios?'iPhone은 Web Bluetooth 미지원 (Bluefy 앱 사용)':inapp?'앱 내 브라우저 미지원 (Chrome으로 열기)':(window.isSecureContext?'이 브라우저는 블루투스 미지원 (Chrome 사용)':'https 주소로 열기');
    message(); return;
  }
  const id=++session; ui.connect.disabled=true; message('장갑 검색 중…');
  try{
    device=await navigator.bluetooth.requestDevice({filters:[{services:[uuid(1)]},{name:'HandPose'},{name:'SURGlove'}], optionalServices:[uuid(1)]});
    device.addEventListener('gattserverdisconnected',()=>{ if(id===session) connection(false,'장갑 연결이 끊겼습니다.'); },{once:true});
    const server=await device.gatt.connect(), service=await server.getPrimaryService(uuid(1));
    command=await service.getCharacteristic(uuid(3));
    const frames=await service.getCharacteristic(uuid(2));
    const keepalive=()=>command.writeValueWithoutResponse(Uint8Array.of(107));
    frames.addEventListener('characteristicvaluechanged',ev=>{ if(id===session) receive(ev.target.value); });
    await frames.startNotifications(); await keepalive();
    connection(true,'연결됨 · 2초간 손끝을 대지 마세요 (영점)');
    heartbeat=setInterval(()=>keepalive().catch(()=>device.gatt.disconnect()),1000);
  }catch(e){ if(e.name!=='NotFoundError'||!/cancel/i.test(e.message)) why=/adapter|Bluetooth.*(off|not available)/i.test(e.message)?'폰 블루투스·위치 켜기':e.name==='SecurityError'?'블루투스 권한 허용':e.message.slice(0,60); if(device?.gatt.connected) device.gatt.disconnect(); connection(false,'연결 실패 · '+e.message); }
}
ui.connect.onclick=connect;
ui.full.onclick=()=>{ const st=ui.hand.parentElement;
  if(document.fullscreenElement) document.exitFullscreen().catch(()=>{}); else st.requestFullscreen?.().catch(()=>{}); };
document.addEventListener('fullscreenchange',()=>{ ui.full.setAttribute('aria-label',document.fullscreenElement?'전체 화면 끝내기':'전체 화면'); });
ui.zero.onclick=()=>fingers.forEach(f=>f.zero());
ui.pose0.onclick=()=>{
  poseZero=fingers.map(f=>f.pose?f.pose.slice():[0,0,0,0]); neutral=inverse(attitude);
  try{ localStorage.setItem('surglove-tactile-ref',JSON.stringify({poseZero,neutral})); }catch{}
};
window.addEventListener('keydown',ev=>{ const k=ev.key.toLowerCase(); if(k==='n'&&!ui.pose0.disabled) ui.pose0.click(); if(k==='r'&&!ui.zero.disabled) ui.zero.click(); });

// ---------------------------------------------------------------- drawing
const rows=fingers.map((fg,i)=>{
  const row=document.createElement('div'); row.className='row';
  row.innerHTML=`<span class="name">${NAMES[i]}</span><div class="bar"><i></i></div><b>0.0 N</b>
    <svg viewBox="-12 -13 24 26"><rect x="-9.5" y="-10.5" width="19" height="21" rx="3"/><circle r="0"/><line/></svg>`;
  ui.forces.appendChild(row);
  return {bar:row.querySelector('i'), val:row.querySelector('b'), dot:row.querySelector('circle'), arr:row.querySelector('line')};
});
const drawMesh=createGloveMesh(ui.hand,hand);
// fingertip pad / tip vertices on the rest mesh (distal segment, most palmar and most distal)
const col=(f,i)=>hand.frames[f].map(r=>r[i]);
const TIPS=[0,1,2,3,4].map(f=>{
  const fwd=col(f,1), up=col(f,2), sk=hand.skin, ids=[];
  for(let v=0;v<sk.points.length;v++) if(sk.membership[v][f]>0.8&&sk.weights[f][2][v]>0.8) ids.push(v);
  const score=(v,a,b)=>a*dot(sk.points[v],fwd)-b*dot(sk.points[v],up);
  const pick=(a,b)=>ids.reduce((m,v)=>score(v,a,b)>score(m,a,b)?v:m,ids[0]);
  return {pad:pick(0.35,1), tip:pick(1,0.1), ring:ids.filter((_,i)=>i%Math.max(1,Math.floor(ids.length/12))===0)};
});
const add=(a,b,s=1)=>a.map((v,i)=>v+s*b[i]);
const norm=a=>{const l=Math.hypot(...a)||1;return a.map(v=>v/l);};
function arrow(cx,a,b,color,width){
  const dx=b[0]-a[0], dy=b[1]-a[1], l=Math.hypot(dx,dy); if(l<3) return;
  const ux=dx/l, uy=dy/l, hd=Math.min(10,0.4*l)+width;
  cx.strokeStyle=color; cx.fillStyle=color; cx.lineWidth=width; cx.lineCap='round';
  cx.beginPath(); cx.moveTo(a[0],a[1]); cx.lineTo(b[0]-ux*hd*.6,b[1]-uy*hd*.6); cx.stroke();
  cx.beginPath(); cx.moveTo(b[0],b[1]); cx.lineTo(b[0]-ux*hd-uy*hd*.5,b[1]-uy*hd+ux*hd*.5); cx.lineTo(b[0]-ux*hd+uy*hd*.5,b[1]-uy*hd-ux*hd*.5); cx.closePath(); cx.fill();
}
const MM_PER_N=2, MAX_MM=24, PAD_OUT=4;
function drawForces(w,h,dpr){
  const c=ui.fx; if(c.width!==Math.round(w*dpr)||c.height!==Math.round(h*dpr)){ c.width=Math.round(w*dpr); c.height=Math.round(h*dpr); }
  const cx=c.getContext('2d'); cx.setTransform(dpr,0,0,dpr,0,0); cx.clearRect(0,0,w,h);
  if(!drawMesh||!drawMesh.project) return;
  fingers.forEach((fg,f)=>{
    const o=fg.out; if(!o.contact) return;
    const T=TIPS[f], pad=drawMesh.probe(T.pad), tip=drawMesh.probe(T.tip).p;
    const cen=T.ring.reduce((s,v)=>add(s,drawMesh.probe(v).p,1/T.ring.length),[0,0,0]);
    let n=pad.n; if(dot(n,add(pad.p,cen,-1))<0) n=n.map(x=>-x);          // outward from the finger
    const vdir=norm(add(add(tip,pad.p,-1),n,-dot(add(tip,pad.p,-1),n)));   // along the finger, toward the tip
    const udir=cross(vdir,n);                                               // board x = y cross z
    const P=add(add(add(pad.p,n,PAD_OUT),udir,0.5*o.u),vdir,0.5*o.v);       // contact point on the pad surface
    const L=Math.min(MAX_MM,MM_PER_N*o.F);
    const p0=drawMesh.project(P), pn=drawMesh.project(add(P,n,L));
    const ps=drawMesh.project(add(add(P,udir,MM_PER_N*o.Fu),vdir,MM_PER_N*o.Fv));
    if(!p0) return;
    cx.fillStyle='rgba(210,85,47,.28)'; cx.beginPath(); cx.arc(p0[0],p0[1],5+2.5*Math.sqrt(o.F),0,7); cx.fill();
    cx.fillStyle='#d2552f'; cx.beginPath(); cx.arc(p0[0],p0[1],3,0,7); cx.fill();
    arrow(cx,pn,p0,'#c0392b',2.4);                                          // normal force pushes into the pad
    if(Math.hypot(o.Fu,o.Fv)>0.3) arrow(cx,p0,ps,'#2a78d6',2);            // shear along the pad
    cx.font='600 13px system-ui,sans-serif'; cx.lineWidth=3; cx.strokeStyle='rgba(255,255,255,.85)';
    cx.strokeText(o.F.toFixed(1)+' N',pn[0]+6,pn[1]-4); cx.fillStyle='#7a1f12'; cx.fillText(o.F.toFixed(1)+' N',pn[0]+6,pn[1]-4);
  });
}
let lastT=performance.now();
function draw(){
  compute();
  const t=performance.now(), dt=Math.min(.1,(t-lastT)/1000); lastT=t;
  fingers.forEach((fg,f)=>{
    const target=fg.pose?fg.pose.map((v,i)=>v-poseZero[f][i]):[0,0,0,0];
    shown[f]=shown[f].map((v,i)=>{ const g=target[i]-v, tau=.06+(.35-.06)*Math.exp(-Math.abs(g)/4); return v+g*(1-Math.exp(-dt/tau)); });
    const o=fg.out, r=rows[f];
    r.bar.style.width=Math.min(100,o.F/15*100)+'%'; r.bar.style.background=o.contact?'#d2552f':'#9aa7b4';
    r.val.textContent=o.F.toFixed(1)+' N';
    r.dot.setAttribute('r',o.contact?1.4+0.35*Math.sqrt(o.F):0); r.dot.setAttribute('cx',o.u); r.dot.setAttribute('cy',-o.v);
    const sh=o.contact?2.5:0; r.arr.setAttribute('x1',o.u); r.arr.setAttribute('y1',-o.v);
    r.arr.setAttribute('x2',o.u+sh*o.Fu); r.arr.setAttribute('y2',-o.v-sh*o.Fv);
  });
  const canvas=ui.hand, w=canvas.clientWidth, h=canvas.clientHeight, dpr=Math.min(2,devicePixelRatio);
  if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){ canvas.width=Math.round(w*dpr); canvas.height=Math.round(h*dpr); }
  if(drawMesh&&w&&h) drawMesh(shown.map(q=>q.map(x=>x*rad)),mul(neutral,attitude),w,h);
  if(w&&h) drawForces(w,h,dpr);
  message();
  requestAnimationFrame(draw);
}
requestAnimationFrame(draw);
