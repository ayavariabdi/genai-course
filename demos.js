/* Live concept demos. Each demo is built on an example from the lecture slides.
   window.DEMOS[lectureId] = {title, slides, build(host)} */
(function(){
const h=(html)=>{const t=document.createElement("template");t.innerHTML=html.trim();return t.content.firstElementChild};
const sig=x=>1/(1+Math.exp(-x));
const f2=x=>(Math.round(x*100)/100).toFixed(2);
const fmtInt=n=>Math.round(n).toLocaleString("en-US");
function slider(label,min,max,step,val,fmt=f2){
  const id="s"+Math.random().toString(36).slice(2,8);
  const n=h(`<label class="dm-sl" for="${id}"><span>${label}</span><input id="${id}" type="range" min="${min}" max="${max}" step="${step}" value="${val}"><output></output></label>`);
  const i=n.querySelector("input"),o=n.querySelector("output");
  const upd=()=>o.textContent=fmt(+i.value);upd();i.addEventListener("input",upd);
  return {n,i,get v(){return +i.value},set v(x){i.value=x;upd()}};
}
function onResize(node,fn){const ro=new ResizeObserver(()=>fn());ro.observe(node);return ro}
const css=v=>getComputedStyle(document.documentElement).getPropertyValue(v).trim();


/* ---------- Lecture 7: forward diffusion with the linear schedule ---------- */
function fwd(host){
  host.innerHTML="";
  const T=1000,b1=1e-4,bT=0.02,beta=[],abar=[];let p=1;
  for(let t=1;t<=T;t++){const b=b1+(bT-b1)*(t-1)/(T-1);beta[t]=b;p*=1-b;abar[t]=p}abar[0]=1;beta[0]=0;
  const N=64;let x0=new Float32Array(N*N),eps=new Float32Array(N*N),seed=7;
  const rng=()=>{seed|=0;seed=seed+0x6D2B79F5|0;let r=Math.imul(seed^seed>>>15,1|seed);r=r+Math.imul(r^r>>>7,61|r)^r;return ((r^r>>>14)>>>0)/4294967296};
  const gauss=()=>{const u=1-rng(),v=rng();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v)};
  const newNoise=()=>{for(let i=0;i<N*N;i++)eps[i]=gauss()};
  function fromCanvas(draw){const c=document.createElement("canvas");c.width=c.height=N;const g=c.getContext("2d");g.fillStyle="#000";g.fillRect(0,0,N,N);draw(g);
    const d=g.getImageData(0,0,N,N).data;for(let i=0;i<N*N;i++){const v=(d[4*i]*.299+d[4*i+1]*.587+d[4*i+2]*.114)/255;x0[i]=v*2-1}}
  const presets={
    digit:g=>{g.fillStyle="#fff";g.font="bold 54px Arial, sans-serif";g.textAlign="center";g.textBaseline="middle";g.fillText("7",N/2,N/2+3)},
    smile:g=>{g.strokeStyle="#fff";g.fillStyle="#fff";g.lineWidth=5;g.beginPath();g.arc(32,32,24,0,7);g.stroke();g.beginPath();g.arc(23,25,4,0,7);g.arc(41,25,4,0,7);g.fill();g.beginPath();g.arc(32,34,13,.2,Math.PI-.2);g.stroke()},
    shapes:g=>{g.fillStyle="#fff";g.fillRect(8,8,20,20);g.beginPath();g.arc(44,44,12,0,7);g.fill();g.fillStyle="#888";g.beginPath();g.moveTo(42,8);g.lineTo(58,28);g.lineTo(26,28);g.fill()}
  };
  const root=h(`<div class="dm"><div class="dm-2">
    <div class="panel-in"><h4>Step t and the image</h4>
      <div class="inl"><label>Step t (0–1000)<input type="number" id="ft" min="0" max="1000" value="250"></label></div>
      <div class="fsl"></div>
      <div class="row seg" id="fjump">${[0,50,100,250,500,750,1000].map(t=>`<button type="button" class="btn" data-t="${t}">${t}</button>`).join("")}</div>
      <p class="note" style="margin-top:12px">Image x₀:</p>
      <div class="row seg" id="fimg"><button type="button" class="btn on" data-p="digit">Digit 7</button><button type="button" class="btn" data-p="smile">Smiley</button><button type="button" class="btn" data-p="shapes">Shapes</button><label class="btn" style="cursor:pointer">Your image<input type="file" accept="image/*" id="fup" hidden></label></div>
      <div class="row"><button type="button" class="btn" id="fnew">New noise ε</button></div>
      <p class="note">ε is drawn once and reused for every t, exactly as in the shortcut formula.</p></div>
    <div class="panel-in"><h4>x₀ → x<sub>t</sub></h4>
      <div class="fimgs"><figure><canvas id="fc0" width="64" height="64"></canvas><figcaption>x₀ (clean)</figcaption></figure><span class="fop">+</span><figure><canvas id="fce" width="64" height="64"></canvas><figcaption>ε (noise)</figcaption></figure><span class="fop">=</span><figure class="big"><canvas id="fct" width="64" height="64"></canvas><figcaption id="fcap">x<sub>t</sub></figcaption></figure></div>
      <p class="dm-eq" id="feq"></p></div></div>
    <div class="dm-2"><div class="panel-in"><h4>Linear schedule: β<sub>t</sub> grows from 0.0001 to 0.02</h4><div class="fig fchart"><svg id="fsb" aria-label="Beta schedule"></svg></div></div>
      <div class="panel-in"><h4>How much image and noise are in x<sub>t</sub></h4><div class="fig fchart"><svg id="fsw" aria-label="Signal and noise weights"></svg></div></div></div>
    <div class="panel-in"><h4>The same image along the forward process</h4><div class="fstrip" id="fstrip"></div><p class="note">Select a step to jump to it. Details disappear first, then shapes, until only noise is left.</p></div></div>`);
  const $=s=>root.querySelector(s);
  const sl=slider("Step t",0,1000,1,250,x=>String(x));$(".fsl").append(sl.n);
  function paint(cv,arr){const g=cv.getContext("2d"),im=g.createImageData(N,N);for(let i=0;i<N*N;i++){const v=Math.max(0,Math.min(255,Math.round((arr[i]+1)/2*255)));im.data[4*i]=im.data[4*i+1]=im.data[4*i+2]=v;im.data[4*i+3]=255}g.putImageData(im,0,0)}
  const xt=t=>{const a=Math.sqrt(abar[t]),b=Math.sqrt(1-abar[t]),o=new Float32Array(N*N);for(let i=0;i<N*N;i++)o[i]=a*x0[i]+b*eps[i];return o};
  function chart(svg,series,t,ymax,fmtY){const W=svg.clientWidth,H=svg.clientHeight;if(!W)return;const L=44,R=12,Tp=10,B=26,X=v=>L+v/T*(W-L-R),Y=v=>H-B-v/ymax*(H-B-Tp);
    const mu=css("--mute"),hair=css("--hair"),br=css("--brick"),ink=css("--ink");
    let g=`<line x1="${L}" x2="${W-R}" y1="${H-B}" y2="${H-B}" stroke="${hair}"/>`;
    for(const v of [0,ymax/2,ymax])g+=`<text x="${L-6}" y="${Y(v)+4}" text-anchor="end" font-size="11" fill="${mu}">${fmtY(v)}</text><line x1="${L}" x2="${W-R}" y1="${Y(v)}" y2="${Y(v)}" stroke="${hair}" stroke-dasharray="2 4"/>`;
    for(const v of [0,250,500,750,1000])g+=`<text x="${X(v)}" y="${H-8}" text-anchor="middle" font-size="11" fill="${mu}">${v}</text>`;
    series.forEach(([f,col,lab],k)=>{let d="";for(let s=0;s<=T;s+=5)d+=(s?"L":"M")+X(s).toFixed(1)+","+Y(f(s)).toFixed(1);g+=`<path d="${d}" fill="none" stroke="${col}" stroke-width="2.5"/><text x="${W-R}" y="${Tp+12+k*15}" text-anchor="end" font-size="12" font-weight="600" fill="${col}">${lab}</text>`});
    g+=`<line x1="${X(t)}" x2="${X(t)}" y1="${Tp}" y2="${H-B}" stroke="${ink}" stroke-width="1.5"/>`;
    series.forEach(([f,col])=>{g+=`<circle cx="${X(t)}" cy="${Y(f(t))}" r="5" fill="${col}" stroke="${css("--panel")}" stroke-width="2"/>`});
    svg.innerHTML=g}
  function charts(){const t=sl.v;
    chart($("#fsb"),[[s=>beta[s],css("--brick"),"βₜ"]],t,0.02,v=>v.toFixed(v?3:0));
    chart($("#fsw"),[[s=>Math.sqrt(abar[s]),css("--ink"),"√ᾱₜ (image weight)"],[s=>Math.sqrt(1-abar[s]),css("--brick"),"√(1−ᾱₜ) (noise weight)"]],t,1,v=>v.toFixed(1))}
  function strip(){$("#fstrip").innerHTML=[0,50,100,250,500,750,1000].map(t=>`<button type="button" data-t="${t}" class="${t===sl.v?"on":""}"><canvas width="64" height="64"></canvas><span>t = ${t}<br>ᾱ = ${abar[t].toFixed(3)}</span></button>`).join("");
    $("#fstrip").querySelectorAll("canvas").forEach((cv,k)=>paint(cv,xt([0,50,100,250,500,750,1000][k])))}
  function upd(){let t=Math.round(sl.v);$("#ft").value=t;
    paint($("#fc0"),x0);paint($("#fce"),eps);paint($("#fct"),xt(t));
    $("#fcap").innerHTML=`x<sub>${t}</sub>`;
    const a=abar[t];
    $("#feq").innerHTML=`βₜ = ${t?beta[t].toFixed(5):"—"} &nbsp; αₜ = 1 − βₜ = ${t?(1-beta[t]).toFixed(5):"—"} &nbsp; ᾱₜ = ${a.toFixed(3)}<br>x<sub>${t}</sub> = <strong>${Math.sqrt(a).toFixed(3)}</strong> · x₀ + <strong>${Math.sqrt(1-a).toFixed(3)}</strong> · ε<br><span class="note">${a>.8?"The image is still clearly visible.":a>.3?"Noise is now comparable to the image; fine details are gone.":a>.02?"Only a faint trace of the shape is left.":"Almost pure Gaussian noise: no structure is left."}</span>`;
    $("#fjump").querySelectorAll("button").forEach(b=>b.classList.toggle("on",+b.dataset.t===t));
    $("#fstrip").querySelectorAll("button").forEach(b=>b.classList.toggle("on",+b.dataset.t===t));
    charts()}
  sl.i.addEventListener("input",upd);
  $("#ft").addEventListener("input",()=>{const v=Math.max(0,Math.min(1000,Math.round(+$("#ft").value||0)));sl.v=v;upd()});
  const jump=e=>{const b=e.target.closest("button[data-t]");if(b){sl.v=+b.dataset.t;upd()}};
  $("#fjump").onclick=jump;$("#fstrip").onclick=jump;
  $("#fimg").onclick=e=>{const b=e.target.closest("button[data-p]");if(!b)return;$("#fimg").querySelectorAll(".btn").forEach(x=>x.classList.toggle("on",x===b));fromCanvas(presets[b.dataset.p]);strip();upd()};
  $("#fup").onchange=e=>{const f=e.target.files[0];if(!f)return;const img=new Image();img.onload=()=>{fromCanvas(g=>{const s=Math.min(img.width,img.height);g.drawImage(img,(img.width-s)/2,(img.height-s)/2,s,s,0,0,N,N)});URL.revokeObjectURL(img.src);$("#fimg").querySelectorAll(".btn").forEach(x=>x.classList.toggle("on",x.tagName==="LABEL"));strip();upd()};img.src=URL.createObjectURL(f)};
  $("#fnew").onclick=()=>{seed=(Math.random()*1e9)|0;newNoise();strip();upd()};
  host.append(root);fromCanvas(presets.digit);newNoise();strip();upd();
  onResize($("#fsb"),charts);
}

/* ---------- Lecture 2: reparameterization trick ---------- */
function vae(host){
  host.innerHTML="";
  const root=h(`<div class="dm"><div class="dm-ctl"></div><div class="dm-out"><div class="fig dm-fig"><svg aria-label="Distribution of z"></svg></div><p class="dm-eq" aria-live="polite"></p></div></div>`);
  const ctl=root.querySelector(".dm-ctl"),svg=root.querySelector("svg"),eq=root.querySelector(".dm-eq");
  const mu=slider("μ (mean from the encoder)",-3,3,0.1,0.5),sd=slider("σ (standard deviation from the encoder)",0.1,2,0.05,1);
  const btn=h(`<div class="row"><button class="btn primary" type="button">Sample ε ~ N(0, I)</button><button class="btn" type="button">Clear samples</button></div>`);
  ctl.append(mu.n,sd.n,btn,h(`<p class="note">The randomness lives only in ε, which is independent of the encoder. So z is a differentiable function of μ and σ, and gradients can flow back through them.</p>`));
  let eps=[],last=null;
  const N=(x,m,s)=>Math.exp(-((x-m)**2)/(2*s*s))/(s*Math.sqrt(2*Math.PI));
  function draw(){
    const W=svg.clientWidth,H=svg.clientHeight;if(!W)return;
    const pad=28,X=x=>pad+(x+5)/10*(W-2*pad),base=H-30;
    const peak=N(mu.v,mu.v,sd.v),pk2=N(0,0,1),scale=(H-60)/Math.max(peak,pk2);
    const path=(m,s)=>{let d="";for(let i=0;i<=120;i++){const x=-5+i/12;d+=(i?"L":"M")+X(x).toFixed(1)+","+(base-N(x,m,s)*scale).toFixed(1)}return d};
    const ink=css("--ink"),br=css("--brick"),mute=css("--mute");
    let g=`<line x1="${pad}" x2="${W-pad}" y1="${base}" y2="${base}" stroke="${mute}"/>`;
    for(let t=-4;t<=4;t+=2)g+=`<text x="${X(t)}" y="${base+18}" text-anchor="middle" font-size="12" fill="${mute}">${t}</text>`;
    g+=`<path d="${path(0,1)}" fill="none" stroke="${mute}" stroke-dasharray="4 4"/>`;
    g+=`<path d="${path(mu.v,sd.v)}" fill="${br}" fill-opacity=".12" stroke="${br}" stroke-width="2.5"/>`;
    eps.forEach((e,k)=>{const z=mu.v+sd.v*e;const yo=base-8-(k%5)*5;g+=`<circle cx="${X(Math.max(-5,Math.min(5,z)))}" cy="${yo}" r="${k===eps.length-1?6:4}" fill="${br}" fill-opacity="${k===eps.length-1?1:.45}"/>`});
    g+=`<text x="${W-pad}" y="18" text-anchor="end" font-size="12" fill="${mute}">dashed: ε ~ N(0,1) · solid: z ~ N(μ, σ²)</text>`;
    svg.innerHTML=g;
    if(last!=null){const z=mu.v+sd.v*last;eq.innerHTML=`z = μ + σ·ε = ${f2(mu.v)} + ${f2(sd.v)} × (${f2(last)}) = <strong>${f2(z)}</strong>`}
    else eq.textContent="Press “Sample ε” to draw noise and compute z = μ + σ·ε.";
  }
  btn.children[0].onclick=()=>{const u=1-Math.random(),v=Math.random();last=Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);eps.push(last);if(eps.length>40)eps.shift();draw()};
  btn.children[1].onclick=()=>{eps=[];last=null;draw()};
  mu.i.addEventListener("input",draw);sd.i.addEventListener("input",draw);
  host.append(root);onResize(svg,draw);
}

/* ---------- Lecture 3: tiny GAN with 2x2 faces ---------- */
function gan(host){
  host.innerHTML="";
  const W=[1,-1,-1,1],B=-1,levels=[0,.25,.5,.75,1];
  let px=[1,0,0,1];
  const root=h(`<div class="dm dm-2">
    <div class="panel-in"><h4>Discriminator D</h4><p class="note">Click a pixel to change its darkness (0 = white, 1 = black).</p>
      <div class="row"><div class="px2" id="dpx"></div><div class="dm-score"><div class="meter"><i></i></div><p class="dm-eq"></p></div></div>
      <div class="row"><button class="btn" type="button" data-p="1,0,0,1">Face (slide 18)</button><button class="btn" type="button" data-p="0.25,1,0.5,0.75">Non-face (slide 18)</button></div></div>
    <div class="panel-in"><h4>Generator G</h4><p class="note">Random input z → four neurons → a 2×2 image (weights from slide 20).</p>
      <div class="zsl"></div><div class="row"><div class="px2" id="gpx"></div><div class="dm-score"><div class="meter"><i></i></div><p class="dm-eq"></p></div></div></div></div>`);
  const dpx=root.querySelector("#dpx"),gpx=root.querySelector("#gpx");
  const shade=v=>`rgb(${Math.round(255*(1-v))},${Math.round(255*(1-v))},${Math.round(255*(1-v))})`;
  const names=["top-left","top-right","bottom-left","bottom-right"];
  dpx.innerHTML=names.map((n,i)=>`<button type="button" data-i="${i}" aria-label="${n} pixel"></button>`).join("");
  gpx.innerHTML=names.map(n=>`<span aria-label="${n}"></span>`).join("");
  const D=p=>{const s=p.reduce((a,v,i)=>a+v*W[i],0)+B;return {s,p:sig(s)}};
  function paint(box,p){[...box.children].forEach((c,i)=>{c.style.background=shade(p[i]);c.textContent=f2(p[i]);c.style.color=p[i]>.5?"#fff":"#111"})}
  function score(el,p){const r=D(p);el.querySelector(".meter i").style.width=(r.p*100)+"%";
    el.querySelector(".dm-eq").innerHTML=`${f2(p[0])} − ${f2(p[1])} − ${f2(p[2])} + ${f2(p[3])} − 1 = ${f2(r.s)}<br>σ(${f2(r.s)}) = <strong>${f2(r.p)}</strong> → ${r.p>=.5?"leans “face”":"leans “not a face”"}`}
  const z=slider("z (random input)",0,1,0.01,0.7);
  root.querySelector(".zsl").append(z.n);
  function upd(){paint(dpx,px);score(dpx.parentElement.querySelector(".dm-score"),px);
    const g=[sig(z.v+1),sig(-z.v-1),sig(-z.v-1),sig(z.v+1)];paint(gpx,g);score(gpx.parentElement.querySelector(".dm-score"),g)}
  dpx.onclick=e=>{const b=e.target.closest("button[data-i]");if(!b)return;const i=+b.dataset.i;px[i]=levels[(levels.indexOf(px[i])+1)%levels.length]??0;upd()};
  root.querySelectorAll("button[data-p]").forEach(b=>b.onclick=()=>{px=b.dataset.p.split(",").map(Number);upd()});
  z.i.addEventListener("input",upd);
  host.append(root);upd();
}


/* ---------- Lecture 4: word-embedding arithmetic (slide 13) ---------- */
function emb(host){
  host.innerHTML="";
  const dims=["royal","man","woman","human"];
  const base={king:[.99,.99,.05,.7],man:[.3,.99,.05,.7],queen:[.99,.05,.99,.6],woman:[.3,.05,.99,.6]};
  let V=JSON.parse(JSON.stringify(base));
  const words=Object.keys(V);
  const opt=sel=>words.map(w=>`<option${w===sel?" selected":""}>${w}</option>`).join("");
  const root=h(`<div class="dm"><div class="panel-in">
    <h4>{ } − { } + { } = ?</h4><p class="note">Pick three words. The vectors are the 4-dimensional embeddings from slide 13; the dimension names are a reading aid.</p>
    <div class="eqb"><select id="ea" aria-label="First word">${opt("king")}</select><span>−</span><select id="eb" aria-label="Word to subtract">${opt("man")}</select><span>+</span><select id="ec" aria-label="Word to add">${opt("woman")}</select><span>=</span><output id="er" class="eres"></output></div>
    <div class="row"><button class="btn" type="button" data-q="king,man,woman">king − man + woman</button><button class="btn" type="button" data-q="queen,woman,man">queen − woman + man</button><button class="btn" type="button" data-q="man,king,queen">man − king + queen</button></div></div>
    <div class="dm-2"><div class="panel-in"><h4>Step by step</h4><div class="scroll"><table class="et" id="et"></table></div><p class="note">Tip: click any number in the word table below to change it and see the result move.</p></div>
    <div class="panel-in"><h4>Closest word (cosine similarity)</h4><div class="bars" id="es"></div><div class="fig efig"><svg aria-label="Words plotted by gender and royalty"></svg></div></div></div>
    <div class="panel-in"><h4>Embedding table (slide 13)</h4><div class="scroll"><table class="et" id="ew"></table></div><div class="row"><button class="btn" type="button" id="erst">Reset to slide values</button></div></div></div>`);
  const $=s=>root.querySelector(s),A=$("#ea"),B=$("#eb"),Cc=$("#ec"),svg=$(".efig svg");
  const cos=(a,b)=>{const d=a.reduce((s,x,i)=>s+x*b[i],0);return d/(Math.hypot(...a)*Math.hypot(...b)||1)};
  const v2=v=>v.map(x=>f2(x));
  let res=[];
  function upd(){
    const a=V[A.value],b=V[B.value],c=V[Cc.value];res=a.map((x,i)=>x-b[i]+c[i]);
    const sims=words.map(w=>({w,s:cos(res,V[w])})).sort((p,q)=>q.s-p.s),best=sims[0];
    $("#er").innerHTML=`<b>${best.w}</b>`;
    $("#et").innerHTML=`<thead><tr><th></th>${dims.map(x=>`<th>${x}</th>`).join("")}</tr></thead><tbody>
      <tr><th>${A.value}</th>${v2(a).map(x=>`<td>${x}</td>`).join("")}</tr>
      <tr><th>− ${B.value}</th>${v2(b).map(x=>`<td>${x}</td>`).join("")}</tr>
      <tr><th>+ ${Cc.value}</th>${v2(c).map(x=>`<td>${x}</td>`).join("")}</tr>
      <tr class="sum"><th>= result</th>${v2(res).map(x=>`<td>${x}</td>`).join("")}</tr>
      <tr><th>${best.w}</th>${v2(V[best.w]).map(x=>`<td>${x}</td>`).join("")}</tr></tbody>`;
    $("#es").innerHTML=sims.map((r,k)=>`<div class="bar${k===0?" hot":""}"><span>${r.w}</span><i style="width:${Math.max(0,r.s*100).toFixed(1)}%"></i><b>${f2(r.s)}</b></div>`).join("");
    plot();
  }
  function table(){
    $("#ew").innerHTML=`<thead><tr><th></th>${dims.map(x=>`<th>${x}</th>`).join("")}</tr></thead><tbody>${words.map(w=>`<tr><th>${w}</th>${V[w].map((x,i)=>`<td><input type="number" step="0.05" min="-2" max="2" value="${x}" data-w="${w}" data-i="${i}" aria-label="${w}, ${dims[i]}"></td>`).join("")}</tr>`).join("")}</tbody>`;
  }
  function plot(){const W=svg.clientWidth,H=svg.clientHeight;if(!W)return;
    const pad=34,ink=css("--ink"),br=css("--brick"),mu=css("--mute"),hair=css("--hair");
    const pts=Object.fromEntries(words.map(w=>[w,V[w]]));pts["result"]=res;
    const gx=v=>v[2]-v[1],gy=v=>v[0];
    const X=x=>pad+(x+1.2)/2.4*(W-2*pad),Y=y=>H-pad-(y+0.1)/1.3*(H-2*pad);
    let g=`<line x1="${pad}" x2="${W-pad}" y1="${Y(0)}" y2="${Y(0)}" stroke="${hair}"/><line x1="${X(0)}" x2="${X(0)}" y1="${pad-10}" y2="${H-pad}" stroke="${hair}"/>`;
    g+=`<text x="${W-pad}" y="${H-10}" text-anchor="end" font-size="12" fill="${mu}">woman − man →</text><text x="${X(0)+6}" y="${pad-14}" font-size="12" fill="${mu}">royal ↑</text>`;
    const ar=(p,q,col,dash)=>`<line x1="${X(gx(p))}" y1="${Y(gy(p))}" x2="${X(gx(q))}" y2="${Y(gy(q))}" stroke="${col}" stroke-width="2.5" ${dash?'stroke-dasharray="6 5"':''} marker-end="url(#ah${col===br?"b":"i"})"/>`;
    g=`<defs><marker id="ahb" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0L8,4L0,8z" fill="${br}"/></marker><marker id="ahi" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0L8,4L0,8z" fill="${mu}"/></marker></defs>`+g;
    g+=ar(V[B.value],V[Cc.value],mu,true)+ar(V[A.value],res,br,false);
    words.forEach(w=>{const v=V[w];g+=`<circle cx="${X(gx(v))}" cy="${Y(gy(v))}" r="7" fill="${ink}"/><text x="${X(gx(v))}" y="${Y(gy(v))-12}" text-anchor="middle" font-size="13" font-weight="600" fill="${ink}">${w}</text>`});
    g+=`<circle cx="${X(gx(res))}" cy="${Y(gy(res))}" r="11" fill="none" stroke="${br}" stroke-width="3"/>`;
    svg.innerHTML=g}
  [A,B,Cc].forEach(s=>s.onchange=upd);
  root.querySelectorAll("button[data-q]").forEach(b=>b.onclick=()=>{[A.value,B.value,Cc.value]=b.dataset.q.split(",");upd()});
  $("#ew").addEventListener("input",e=>{const t=e.target;if(!t.dataset.w)return;const x=parseFloat(t.value);if(!isNaN(x)){V[t.dataset.w][+t.dataset.i]=x;upd()}});
  $("#erst").onclick=()=>{V=JSON.parse(JSON.stringify(base));table();upd()};
  host.append(root);table();upd();onResize(svg,plot);
}


/* ---------- Lecture 4: temperature in next-token sampling ---------- */
function temp(host){
  host.innerHTML="";
  const corpus=["the train left the station on time .", "the train left the station on time .", "the train left the station at noon .", "the train left the station early .", "the train left the station late .", "the train left the city at night .", "the train left the city on time .", "the train left the platform slowly .", "the old train left the platform late .", "the train arrived at the station on time .", "the train arrived at the station late .", "the train arrived at the city at night .", "the train stopped at the station .", "the train stopped at the platform .", "the train crossed the river at night .", "the bus left the station on time .", "the bus left the city early .", "the bus left the depot at noon .", "the bus arrived at the station late .", "the bus arrived at the city on time .", "the bus stopped at the station .", "the old bus left the station slowly ."];
  const tri={},bi={};
  const add=(m,k,w)=>{(m[k]=m[k]||new Map()).set(w,((m[k].get(w))||0)+1)};
  corpus.forEach(s=>{const w=s.split(" ");w.forEach((x,i)=>{if(i>0)add(bi,w[i-1],x);if(i>1)add(tri,w[i-2]+" "+w[i-1],x)})});
  const next=ctx=>{const k=ctx.slice(-2).join(" ");return tri[k]||bi[ctx[ctx.length-1]]||new Map([[".",1]])};
  const dist=(m,T)=>{const e=[...m.entries()],lg=e.map(([,c])=>Math.log(c));
    if(T<=0.001){const mx=Math.max(...lg),i=lg.indexOf(mx);return e.map(([w,c],j)=>({w,c,l:lg[j],p:j===i?1:0}))}
    const z=lg.map(x=>x/T),mz=Math.max(...z),ex=z.map(x=>Math.exp(x-mz)),Z=ex.reduce((a,b)=>a+b,0);return e.map(([w,c],j)=>({w,c,l:lg[j],p:ex[j]/Z}))};
  const sample=ds=>{let r=Math.random(),acc=0;for(const d of ds){acc+=d.p;if(r<=acc)return d.w}return ds[ds.length-1].w};
  const shell=h(`<div class="dm"><div class="row seg modes" role="tablist"><button type="button" class="btn on" data-m="tiny" role="tab" aria-selected="true">Tiny counting model (instant)</button><button type="button" class="btn" data-m="real" role="tab" aria-selected="false">Real LLM: SmolLM2-135M</button></div><div class="m-tiny"></div><div class="m-real" hidden></div></div>`);
  const root=h(`<div class="dm"><div class="dm-2">
    <div class="panel-in"><h4>Prompt and temperature</h4>
      <label class="dm-q">Prompt<select id="tp"><option>the train left the</option><option>the train</option><option>the bus</option><option>the train arrived at the</option></select></label>
      <div class="tsl"></div><div class="row seg" id="tpre"><button type="button" class="btn" data-t="0">0 (greedy)</button><button type="button" class="btn" data-t="0.5">0.5</button><button type="button" class="btn" data-t="1">1</button><button type="button" class="btn" data-t="2">2</button></div>
      <p class="note">p(word) = softmax(logits / T). Low T sharpens the distribution towards the most likely word; high T flattens it, so rare words appear more often. T = 0 means greedy decoding: always take the most likely word.</p></div>
    <div class="panel-in"><h4>Next-word probabilities</h4><p class="note" id="tctx"></p><div class="bars" id="tb"></div></div></div>
    <div class="panel-in"><h4>Generate</h4><div class="row"><button class="btn primary" type="button" id="tg">Generate 5 completions</button><button class="btn" type="button" id="tc">Clear</button></div><div class="gens" id="to" aria-live="polite"></div></div>
    <details class="panel-in"><summary><strong>About this tiny model</strong></summary><p>It is not a Transformer: it is a word-trigram model that counts which word follows each pair of words in 22 short sentences written for this demo, and uses the log of each count as its logit. Words that were seen equally often get equal logits, and so always equal probabilities. The temperature step is the same one a Transformer decoder applies to its output logits before sampling each token (see Lecture 1, slide 26 and the generation settings in Lab 3).</p><ol class="note">${corpus.map(s=>`<li>${s.replace(" .",".")}</li>`).join("")}</ol></details></div>`);
  const $=s=>root.querySelector(s),T=slider("Temperature T",0,2,0.05,1);
  $(".tsl").append(T.n);
  function upd(){const ctx=$("#tp").value.split(" "),ds=dist(next(ctx),T.v).sort((a,b)=>b.p-a.p);
    $("#tctx").textContent=`After “${ctx.join(" ")} …”, at T = ${T.v<=0.001?"0 (greedy)":f2(T.v)}. Compare T = 0.5 and T = 2: the top word gains or loses share.`;
    $("#tb").innerHTML=`<div class="bar th"><span>word (seen)</span><span class="note">probability</span><b class="note">logit</b></div>`+ds.map((d,k)=>`<div class="bar${k===0?" hot":""}"><span>${d.w==="."?"(end)":d.w} <small class="note">${d.c}×</small></span><i style="width:${(d.p*100).toFixed(1)}%"></i><b>${(d.p*100).toFixed(1)}% <small class="note">${f2(d.l)}</small></b></div>`).join("");
    $("#tpre").querySelectorAll("button").forEach(b=>b.classList.toggle("on",Math.abs(+b.dataset.t-T.v)<0.001))}
  function gen(){const ctx0=$("#tp").value.split(" "),out=[];
    for(let n=0;n<5;n++){const c=[...ctx0];for(let i=0;i<14;i++){const w=sample(dist(next(c),T.v));c.push(w);if(w===".")break}
      out.push(`<li><span class="note">${ctx0.join(" ")}</span> <b>${c.slice(ctx0.length).join(" ").replace(" .",".")}</b></li>`)}
    $("#to").insertAdjacentHTML("afterbegin",`<div class="grp"><p class="gh">T = ${T.v<=0.001?"0 (greedy)":f2(T.v)}</p><ol>${out.join("")}</ol></div>`)}
  T.i.addEventListener("input",upd);$("#tp").onchange=upd;
  $("#tpre").onclick=e=>{const b=e.target.closest("button[data-t]");if(b){T.v=+b.dataset.t;upd()}};
  $("#tg").onclick=gen;$("#tc").onclick=()=>{$("#to").innerHTML=""};
  shell.querySelector(".m-tiny").append(root);
  let realBuilt=false;
  shell.querySelector(".modes").onclick=e=>{const b=e.target.closest("button[data-m]");if(!b)return;
    shell.querySelectorAll(".modes button").forEach(x=>{const on=x===b;x.classList.toggle("on",on);x.setAttribute("aria-selected",on)});
    shell.querySelector(".m-tiny").hidden=b.dataset.m!=="tiny";shell.querySelector(".m-real").hidden=b.dataset.m!=="real";
    if(b.dataset.m==="real"&&!realBuilt){realBuilt=true;realLLM(shell.querySelector(".m-real"))}};
  host.append(shell);upd();
}

/* Real small LLM in the browser (Transformers.js + SmolLM2-135M-Instruct, 8-bit, ~137 MB) */
const LLM={lib:null,tok:null,model:null,loading:null};
const LLM_ID="HuggingFaceTB/SmolLM2-135M-Instruct";
function realLLM(host){
  const root=h(`<div class="dm">
    <div class="panel-in"><h4>A real Transformer language model, running in your browser</h4>
      <p class="note">SmolLM2-135M (135 million parameters, decoder-only, like GPT). It downloads once (about 137 MB), then runs offline on your computer: no server, no account. On phones it can be slow.</p>
      <div class="row"><button class="btn primary" type="button" id="rl">Load the model</button><span class="note" id="rs" aria-live="polite"></span></div><div class="meter" id="rpm" hidden><i style="width:0%"></i></div></div>
    <div class="dm-2" id="rui" hidden>
      <div class="panel-in"><h4>Prompt and temperature</h4><label class="dm-q">Prompt<input type="text" id="rp" value="The train left the station and"></label><div class="rts"></div>
        <div class="row seg" id="rpre"><button type="button" class="btn" data-t="0">0 (greedy)</button><button type="button" class="btn" data-t="0.5">0.5</button><button type="button" class="btn" data-t="1">1</button><button type="button" class="btn" data-t="2">2</button></div>
        <p class="note">The bars show the model's real next-token probabilities, softmax(logits / T), for the 10 most likely of its <span id="rv">49,152</span> tokens. A token is often a piece of a word; “␣” marks a leading space.</p></div>
      <div class="panel-in"><h4>Next-token probabilities</h4><p class="note" id="rctx"></p><div class="bars" id="rb"></div></div></div>
    <div class="panel-in" id="rgen" hidden><h4>Generate</h4><div class="row"><button class="btn primary" type="button" id="rg">Generate 3 completions</button><button class="btn" type="button" id="rc">Clear</button><span class="note" id="rgs" aria-live="polite"></span></div><div class="gens" id="ro"></div></div></div>`);
  host.append(root);
  const $=s=>root.querySelector(s),T=slider("Temperature T",0,2,0.05,1);$(".rts").append(T.n);
  let last=null,busy=false,timer=null;
  const shown=s=>s.replace(/\n/g,"↵").replace(/^ /,"␣").replace(/ /g,"␣")||"(empty)";
  const escT=s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
  async function load(){
    if(LLM.model) return;
    if(!LLM.loading) LLM.loading=(async()=>{
      $("#rs").textContent="Loading the Transformers.js library…";
      LLM.lib=await import("https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1");
      const files={};const prog=p=>{if(p.status==="progress"&&p.total){files[p.file]=[p.loaded,p.total];let a=0,t=0;for(const k in files){a+=files[k][0];t+=files[k][1]}
        $("#rpm").hidden=false;$("#rpm i").style.width=(a/t*100).toFixed(1)+"%";$("#rs").textContent=`Downloading model: ${(a/1e6).toFixed(0)} of ${(t/1e6).toFixed(0)} MB`}};
      LLM.tok=await LLM.lib.AutoTokenizer.from_pretrained(LLM_ID,{progress_callback:prog});
      LLM.model=await LLM.lib.AutoModelForCausalLM.from_pretrained(LLM_ID,{dtype:"q8",device:"wasm",progress_callback:prog});
    })();
    await LLM.loading;
  }
  async function nextLogits(text){
    const inp=LLM.tok(text);const out=await LLM.model(inp);const L=out.logits,[,s,v]=L.dims;
    $("#rv").textContent=v.toLocaleString("en-US");return L.data.slice((s-1)*v,s*v);
  }
  function render(){
    if(!last)return;const t=T.v,lg=last.lg,n=lg.length;let mx=-Infinity,arg=0;for(let i=0;i<n;i++)if(lg[i]>mx){mx=lg[i];arg=i}
    let top=[];
    if(t<=0.001){top=[{id:arg,p:1}]}
    else{let Z=0;const ex=new Float64Array(n);for(let i=0;i<n;i++){ex[i]=Math.exp((lg[i]-mx)/t);Z+=ex[i]}
      const idx=[];for(let i=0;i<n;i++){if(idx.length<10||ex[i]>ex[idx[idx.length-1]]){idx.push(i);idx.sort((a,b)=>ex[b]-ex[a]);if(idx.length>10)idx.pop()}}
      top=idx.map(i=>({id:i,p:ex[i]/Z}))}
    const rest=1-top.reduce((a,b)=>a+b.p,0);
    $("#rctx").textContent=`After “${last.text}”, at T = ${t<=0.001?"0 (greedy)":f2(t)}`;
    $("#rb").innerHTML=top.map((r,k)=>`<div class="bar${k===0?" hot":""}"><span>${escT(shown(LLM.tok.decode([r.id])))}</span><i style="width:${(r.p*100).toFixed(1)}%"></i><b>${(r.p*100).toFixed(1)}%</b></div>`).join("")+(t>0.001?`<p class="note">All other tokens together: ${(rest*100).toFixed(1)}%</p>`:"");
    $("#rpre").querySelectorAll("button").forEach(b=>b.classList.toggle("on",Math.abs(+b.dataset.t-t)<0.001));
  }
  async function refresh(){
    const text=$("#rp").value;if(!text.trim()||busy)return;busy=true;$("#rctx").textContent="Computing…";
    try{last={text,lg:await nextLogits(text)};render()}catch(e){$("#rctx").textContent="Could not run the model: "+e.message}
    busy=false;if($("#rp").value!==text)refresh();
  }
  async function gen(){
    const text=$("#rp").value,t=T.v;if(!text.trim())return;$("#rg").disabled=true;
    const grp=h(`<div class="grp"><p class="gh">T = ${t<=0.001?"0 (greedy)":f2(t)}</p><ol></ol></div>`);$("#ro").prepend(grp);
    try{for(let k=0;k<3;k++){$("#rgs").textContent=`Writing completion ${k+1} of 3…`;
        const inp=LLM.tok(text);const opts=t<=0.001?{do_sample:false}:{do_sample:true,temperature:t,top_k:0};
        const out=await LLM.model.generate({...inp,max_new_tokens:24,...opts});
        const full=LLM.tok.batch_decode(out,{skip_special_tokens:true})[0];const cont=full.startsWith(text)?full.slice(text.length):full;
        grp.querySelector("ol").insertAdjacentHTML("beforeend",`<li><span class="note">${escT(text)}</span><b>${escT(cont)}</b></li>`)}
      $("#rgs").textContent=""}
    catch(e){$("#rgs").textContent="Generation failed: "+e.message}
    $("#rg").disabled=false;
  }
  $("#rl").onclick=async()=>{const b=$("#rl");b.disabled=true;
    try{await load();$("#rs").textContent="Model ready. It stays loaded while this page is open.";$("#rpm").hidden=true;b.hidden=true;$("#rui").hidden=false;$("#rgen").hidden=false;refresh()}
    catch(e){LLM.loading=null;b.disabled=false;$("#rs").textContent="The model could not be loaded here. It needs an internet connection to cdn.jsdelivr.net and huggingface.co for the first download, so it works on the published website but not inside the Claude preview. ("+e.message+")"}};
  if(LLM.model){$("#rl").hidden=true;$("#rs").textContent="Model ready.";$("#rui").hidden=false;$("#rgen").hidden=false;refresh()}
  T.i.addEventListener("input",render);
  $("#rpre").onclick=e=>{const b=e.target.closest("button[data-t]");if(b){T.v=+b.dataset.t;render()}};
  $("#rp").addEventListener("input",()=>{clearTimeout(timer);timer=setTimeout(refresh,500)});
  $("#rg").onclick=gen;$("#rc").onclick=()=>{$("#ro").innerHTML=""};
}

/* ---------- Lecture 4: self-attention ---------- */
function attn(host){
  host.innerHTML="";
  const toks=[["The",.03],["animal",.45],["didn’t",.04],["cross",.05],["the",.02],["street",.12],["because",.04],["it",1],["was",.03],["too",.03],["tired",.04]];
  const words=["The","train","left","the","station","on","time"];
  const root=h(`<div class="dm"><div class="panel-in"><h4>What does “it” refer to? (slides 21–22)</h4><p class="note">Weights from “it” to each word. Tap a word to read its weight.</p><div class="atn" role="list"></div><p class="dm-eq" aria-live="polite">“it” attends most to “animal”.</p></div>
  <div class="panel-in"><h4>From scores to weights: softmax(QKᵀ / √dₖ)</h4><p class="note">Set your own raw scores q·k for the query word “train” (sentence from slide 23), then see how scaling by √dₖ and softmax turn them into attention weights that sum to 1.</p>
  <div class="dm-2"><div class="scs"></div><div><div class="dk"></div><div class="bars"></div></div></div></div></div>`);
  const atn=root.querySelector(".atn"),eq=root.querySelector(".dm-eq");
  atn.innerHTML=toks.map(([w,a],i)=>`<button type="button" role="listitem" data-i="${i}" style="--a:${a}"><span>${w}</span><small>${a}</small></button>`).join("");
  atn.onclick=e=>{const b=e.target.closest("button");if(!b)return;const [w,a]=toks[+b.dataset.i];eq.textContent=w==="it"?"“it” attends fully to itself (weight 1 on the slide) and, among the other words, most to “animal”.":`Weight from “it” to “${w}”: ${a}.`};
  const defaults=[1,3,2,1,8,1,2];
  const sls=words.map((w,i)=>slider(`q·k(train, ${w})`,-10,20,0.5,defaults[i],x=>x.toFixed(1)));
  root.querySelector(".scs").append(...sls.map(s=>s.n));
  const dk=slider("dₖ (key dimension)",1,512,1,64,x=>String(x));
  root.querySelector(".dk").append(dk.n);
  const bars=root.querySelector(".bars");
  function upd(){const s=sls.map(x=>x.v/Math.sqrt(dk.v)),m=Math.max(...s),e=s.map(x=>Math.exp(x-m)),Z=e.reduce((a,b)=>a+b,0);
    bars.innerHTML=`<p class="note">Scaled by √${dk.v} = ${f2(Math.sqrt(dk.v))}</p>`+words.map((w,i)=>`<div class="bar"><span>${w}</span><i style="width:${(e[i]/Z*100).toFixed(1)}%"></i><b>${f2(e[i]/Z)}</b></div>`).join("")}
  [...sls,dk].forEach(x=>x.i.addEventListener("input",upd));
  host.append(root);upd();
}


/* ---------- Lecture 5: BPE and Unigram tokenizers on a tiny corpus ---------- */
function tokz(host){
  host.innerHTML="";
  const root=h(`<div class="dm">
    <div class="dm-2"><div class="panel-in"><h4>Training corpus</h4><p class="note">One word per line. Edit it and press Reset.</p>
      <textarea id="kc" rows="9" spellcheck="false" aria-label="Corpus">hug\nhug\npug\nhugs\nhugs\nmug\nlungs\nlungs\nlung</textarea>
      <div class="row"><button class="btn" type="button" id="kr">Reset with this corpus</button></div><p class="note" id="kwc"></p></div>
    <div class="panel-in"><h4>Algorithm</h4><div class="row seg" id="ka" role="tablist"><button type="button" class="btn on" data-a="bpe">BPE: merge up</button><button type="button" class="btn" data-a="uni">Unigram: prune down</button></div>
      <p class="note" id="kexp"></p><label class="dm-sl" id="ktgw"><span id="ktgl">Target vocabulary size</span><input type="range" id="ktg" min="3" max="20" value="8"><output id="ktgo">8</output></label><div class="row"><button class="btn primary" type="button" id="ks">Next step</button><button class="btn" type="button" id="kall">Run all steps</button></div><p class="dm-eq" id="kst" aria-live="polite"></p></div></div>
    <div class="dm-2"><div class="panel-in"><h4>Corpus as tokens</h4><div id="kseg"></div></div>
      <div class="panel-in"><h4 id="kvh">Vocabulary</h4><div class="chips kv" id="kv"></div><div id="kside"></div></div></div>
    <div class="panel-in"><h4>Tokenize a new word</h4><div class="row"><label class="dm-q" style="flex:1">Word<input type="text" id="kt" value="mugs"></label></div><div class="toks" id="ktout"></div><p class="note">Characters never seen in the corpus become [UNK] (unknown).</p></div></div>`);
  const $=s=>root.querySelector(s);
  let algo="bpe",W=[],st={};
  const words=()=>{const c={};$("#kc").value.toLowerCase().split(/\s+/).filter(Boolean).forEach(w=>c[w]=(c[w]||0)+1);return Object.entries(c)};
  function reset(){W=words();
    $("#kwc").textContent=W.map(([w,c])=>`${w} ×${c}`).join(", ");
    if(algo==="bpe"){const chars=[...new Set(W.flatMap(([w])=>[...w]))].sort();st={seg:Object.fromEntries(W.map(([w])=>[w,[...w]])),vocab:chars,merges:[],done:false};
      const tg=$("#ktg"),mx=chars.length+W.reduce((a,[w])=>a+w.length-1,0);tg.min=chars.length+1;tg.max=mx;tg.value=Math.min(mx,chars.length+5);$("#ktgo").textContent=tg.value;$("#ktgl").textContent="Target vocabulary size (BPE stops merging here)"}
    else{const f={};W.forEach(([w,c])=>{for(let i=0;i<w.length;i++)for(let j=i+1;j<=w.length;j++){const s=w.slice(i,j);f[s]=(f[s]||0)+c}});st={freq:f,vocab:Object.keys(f),removed:[],done:false};
      const nc=Object.keys(f).filter(t=>t.length===1).length,tg=$("#ktg");tg.min=nc;tg.max=st.vocab.length;tg.value=Math.min(st.vocab.length,nc+5);$("#ktgo").textContent=tg.value;$("#ktgl").textContent="Target vocabulary size (Unigram stops pruning here)"}
    $("#kexp").textContent=algo==="bpe"?"Start from single characters. Each step counts every adjacent pair of tokens in the corpus (weighted by how often each word occurs) and merges the most frequent pair into a new token. Training stops when the vocabulary reaches the target size.":"Start from every substring of the corpus words. Each token gets a probability, and each word is split into its most probable token sequence. Each step removes the token whose loss hurts the corpus likelihood least, until the target size is reached. Single characters are always kept, so every word can still be tokenized.";
    render("Start: "+(algo==="bpe"?"every word is split into characters.":`all ${st.vocab.length} substrings are in the vocabulary.`))}
  // BPE
  const pairs=()=>{const p={};W.forEach(([w,c])=>{const s=st.seg[w];for(let i=0;i<s.length-1;i++){const k=s[i]+"\u0000"+s[i+1];p[k]=(p[k]||0)+c}});return Object.entries(p).sort((a,b)=>b[1]-a[1])};
  function bpeStep(){const P=pairs();if(!P.length){st.done=true;return "No pairs left: every word is a single token."}
    if(st.vocab.length>=+$("#ktg").value){st.done=true;return `Reached the target size of ${$("#ktg").value} tokens.`}
    const [k,c]=P[0],[a,b]=k.split("\u0000"),m=a+b,ties=P.filter(p=>p[1]===c).length;
    for(const [w] of W){const s=st.seg[w],o=[];for(let i=0;i<s.length;i++){if(i<s.length-1&&s[i]===a&&s[i+1]===b){o.push(m);i++}else o.push(s[i])}st.seg[w]=o}
    st.merges.push([a,b,c]);if(!st.vocab.includes(m))st.vocab.push(m);
    if(st.vocab.length>=+$("#ktg").value)st.done=true;
    return `Merge ${st.merges.length}: “${a}” + “${b}” → “${m}” (pair seen ${c} times${ties>1?`; ${ties} pairs tie, so the first one found in the corpus wins`:""})${st.done?" — target size reached.":""}`}
  const bpeTok=w=>{let s=[...w].map(ch=>st.vocab.includes(ch)?ch:"[UNK]");for(const [a,b] of st.merges){const o=[];for(let i=0;i<s.length;i++){if(i<s.length-1&&s[i]===a&&s[i+1]===b){o.push(a+b);i++}else o.push(s[i])}s=o}return s.map(t=>({t}))};
  // Unigram
  // probabilities: start from substring frequencies, then a few rounds of hard EM (count tokens in the best segmentations)
  const em=V=>{let Z=0;V.forEach(t=>Z+=st.freq[t]);let P=Object.fromEntries(V.map(t=>[t,st.freq[t]/Z]));
    for(let it=0;it<4;it++){const c=Object.fromEntries(V.map(t=>[t,0.01]));W.forEach(([w,n])=>viterbi(w,P).toks.forEach(x=>{if(x.t in c)c[x.t]+=n}));let S=0;V.forEach(t=>S+=c[t]);P=Object.fromEntries(V.map(t=>[t,c[t]/S]))}return P};
  const probs=()=>em(st.vocab);
  function viterbi(w,P){const n=w.length,best=Array(n+1).fill(-Infinity),bk=Array(n+1).fill(-1);best[0]=0;
    for(let e=1;e<=n;e++)for(let s=0;s<e;s++){const t=w.slice(s,e);if(P[t]>0){const v=best[s]+Math.log(P[t]);if(v>best[e]){best[e]=v;bk[e]=s}}}
    if(best[n]===-Infinity)return {toks:[...w].map(ch=>({t:P[ch]?ch:"[UNK]"})),lp:-Infinity};
    const out=[];let e=n;while(e>0){const s=bk[e];out.unshift({t:w.slice(s,e),p:P[w.slice(s,e)]});e=s}return {toks:out,lp:best[n]}}
  const loss=P=>W.reduce((a,[w,c])=>a-c*viterbi(w,P).lp,0);
  function uniStep(){const cand=st.vocab.filter(t=>t.length>1);
    if(!cand.length||st.vocab.length<=+$("#ktg").value){st.done=true;return st.vocab.length<=+$("#ktg").value?`Reached the target size of ${$("#ktg").value} tokens.`:"Only single characters are left."}
    const base=loss(probs());let bestT=null,bestL=Infinity;
    for(const t of cand){const L=loss(em(st.vocab.filter(x=>x!==t)));if(L<bestL-1e-9){bestL=L;bestT=t}}
    st.vocab=st.vocab.filter(x=>x!==bestT);st.removed.push([bestT,bestL-base]);
    const dl=bestL-base;
    if(st.vocab.length<=+$("#ktg").value)st.done=true;
    return `Removed “${bestT}”: corpus loss ${f2(base)} → ${f2(bestL)} (${Math.abs(dl)<0.05?"almost no change":dl>0?"+"+f2(dl):f2(dl)}; the cheapest token to lose)${st.done?" — target size reached.":""}`}
  function render(msg){
    $("#kst").textContent=msg||"";
    let segs;
    if(algo==="bpe")segs=W.map(([w,c])=>[w,c,st.seg[w].map(t=>({t}))]);
    else{const P=probs();segs=W.map(([w,c])=>[w,c,viterbi(w,P).toks])}
    $("#kseg").innerHTML=`<table class="et"><tbody>${segs.map(([w,c,ts])=>`<tr><th>${w} <small class="note">×${c}</small></th><td style="text-align:left"><span class="toks">${ts.map(x=>`<i>${x.t}</i>`).join("")}</span></td></tr>`).join("")}</tbody></table>`;
    if(algo==="bpe"){$("#kvh").textContent=`Vocabulary (${st.vocab.length} tokens)`;$("#kv").innerHTML=st.vocab.map((t,i)=>`<span class="${i>=st.vocab.length-st.merges.length?"new":""}">${t}</span>`).join("");
      const P=pairs().slice(0,6);
      $("#kside").innerHTML=`<p class="note" style="margin-top:12px">Most frequent adjacent pairs now:</p>`+(P.length?P.map(([k,c],i)=>`<div class="bar${i===0?" hot":""}"><span>${k.replace("\u0000"," + ")}</span><i style="width:${c/P[0][1]*100}%"></i><b>${c}</b></div>`).join(""):`<p class="note">none</p>`)+(st.merges.length?`<p class="note" style="margin-top:10px">Merges learned, in order: ${st.merges.map(([a,b])=>a+b).join(" → ")}</p>`:"")}
    else{const P=probs(),sorted=[...st.vocab].sort((a,b)=>P[b]-P[a]);$("#kvh").textContent=`Vocabulary (${st.vocab.length} tokens) with probabilities`;
      $("#kv").innerHTML=sorted.map(t=>`<span>${t} <small>${P[t].toFixed(3)}</small></span>`).join("");
      $("#kside").innerHTML=`<p class="dm-eq">Corpus loss (−log-likelihood): <strong>${f2(loss(P))}</strong></p>`+(st.removed.length?`<p class="note">Removed so far: ${st.removed.map(([t])=>t).join(", ")}</p>`:"")}
    $("#ks").disabled=$("#kall").disabled=!!st.done;testTok()}
  function testTok(){const w=$("#kt").value.toLowerCase().trim();if(!w){$("#ktout").innerHTML="";return}
    const ts=algo==="bpe"?bpeTok(w):viterbi(w,probs()).toks;$("#ktout").innerHTML=ts.map(x=>`<i class="${x.t==="[UNK]"?"unk":""}">${x.t}</i>`).join("")+`<span class="note"> ${ts.length} token${ts.length>1?"s":""}</span>`}
  const step=()=>{const m=algo==="bpe"?bpeStep():uniStep();render(m)};
  $("#ks").onclick=step;$("#kall").onclick=()=>{let m="",n=0;while(!st.done&&n<200){m=algo==="bpe"?bpeStep():uniStep();n++}render(m+(m.includes("target size")?"":" — finished."))};
  $("#kr").onclick=reset;$("#kt").oninput=testTok;
  $("#ktg").oninput=()=>{$("#ktgo").textContent=$("#ktg").value;if(algo==="uni")st.done=st.vocab.length<=+$("#ktg").value||!st.vocab.some(t=>t.length>1);else st.done=st.vocab.length>=+$("#ktg").value||!pairs().length;$("#ks").disabled=$("#kall").disabled=st.done};
  $("#ka").onclick=e=>{const b=e.target.closest("button[data-a]");if(!b)return;algo=b.dataset.a;$("#ka").querySelectorAll("button").forEach(x=>x.classList.toggle("on",x===b));reset()};
  host.append(root);reset();
}

/* ---------- Lecture 5: LoRA parameter calculator ---------- */
function lora(host){
  host.innerHTML="";
  const root=h(`<div class="dm dm-2"><div class="panel-in"><h4>Weight matrix and rank</h4>
    <div class="row"><button class="btn" type="button" data-p="3,3,1">Toy example (slide 51)</button><button class="btn" type="button" data-p="4096,4096,8">Real scale (slide 51)</button></div>
    <div class="inl"><label>d (rows)<input type="number" min="1" max="65536" value="4096" id="ld"></label><label>k (columns)<input type="number" min="1" max="65536" value="4096" id="lk"></label></div>
    <p class="note">Rank r (slide 52: typical values 4, 8, 16, 32)</p><div class="row seg" id="lr">${[1,4,8,16,32,64].map(r=>`<button type="button" class="btn" data-r="${r}">${r}</button>`).join("")}</div></div>
    <div class="panel-in"><h4>Trainable parameters</h4><div class="bars" id="lb"></div><p class="dm-eq" id="leq" aria-live="polite"></p>
    <p class="note">W stays frozen; only A (d × r) and B (r × k) are learned. At inference W′ = W + AB.</p></div></div>`);
  const d=root.querySelector("#ld"),k=root.querySelector("#lk"),seg=root.querySelector("#lr"),lb=root.querySelector("#lb"),eq=root.querySelector("#leq");
  let r=8;
  function upd(){const D=Math.max(1,+d.value||1),K=Math.max(1,+k.value||1),full=D*K,lo=r*(D+K),pct=lo/full*100;
    seg.querySelectorAll("button").forEach(b=>b.classList.toggle("on",+b.dataset.r===r));
    lb.innerHTML=`<div class="bar"><span>Full fine-tuning</span><i style="width:100%"></i><b>${fmtInt(full)}</b></div><div class="bar hot"><span>LoRA, r = ${r}</span><i style="width:${Math.min(100,pct).toFixed(2)}%;min-width:3px"></i><b>${fmtInt(lo)}</b></div>`;
    eq.innerHTML=`Full: ${fmtInt(D)} × ${fmtInt(K)} = ${fmtInt(full)}<br>LoRA: ${r} × (${fmtInt(D)} + ${fmtInt(K)}) = ${fmtInt(lo)}<br>→ <strong>${pct<1?pct.toFixed(2):pct.toFixed(1)}%</strong> of the weights are trained${lo>full?" (more than full fine-tuning: r is too large for this matrix)":""}`}
  seg.onclick=e=>{const b=e.target.closest("button[data-r]");if(b){r=+b.dataset.r;upd()}};
  root.querySelectorAll("button[data-p]").forEach(b=>b.onclick=()=>{const [a,c,rr]=b.dataset.p.split(",").map(Number);d.value=a;k.value=c;r=rr;upd()});
  d.oninput=upd;k.oninput=upd;host.append(root);upd();
}

/* ---------- Lecture 6: chunking, BM25, similarity ---------- */
function rag(host,course){
  host.innerHTML="";
  const L6=course&&course.lectures.find(l=>l.id===6);
  const pick=n=>(L6&&L6.slides.find(s=>s.n===n)||{text:""}).text;
  const text=(pick(40)+" "+pick(37)+" "+pick(33)).replace(/\|/g," ").replace(/\s+/g," ").trim()||"Large documents are usually too long to be retrieved or processed efficiently.";
  const words=text.split(" ");
  const root=h(`<div class="dm">
   <div class="panel-in"><h4>1 · Fixed-size chunking with overlap (slide 41)</h4><p class="note">The passage is text from slides 33, 37 and 40. Chunk size is counted in words here.</p><div class="dm-2"><div class="csl"></div><div class="cinfo dm-eq"></div></div><div class="chunks"></div></div>
   <div class="panel-in"><h4>2 · Rank the chunks with BM25 (slides 33–34)</h4><div class="dm-2"><div><label class="dm-q">Query<input type="search" id="bq" value="chunk size too large"></label><div class="bsl"></div></div><div class="bres"></div></div></div>
   <div class="panel-in"><h4>3 · Cosine, dot product and Euclidean distance (slide 52)</h4><p class="note">Drag the tips of the query vector q and the document vector d.</p><div class="dm-2"><div class="fig vfig"><svg aria-label="Two vectors"></svg></div><div><label class="chk"><input type="checkbox" id="vn"> Normalise both to unit length</label><div class="vres dm-eq"></div></div></div></div></div>`);
  const size=slider("Chunk size (words)",8,80,1,30,x=>String(x)),ov=slider("Overlap (words)",0,30,1,6,x=>String(x));
  root.querySelector(".csl").append(size.n,ov.n);
  const k1=slider("k₁ (term-frequency saturation)",0.5,2.5,0.1,1.2),bb=slider("b (length normalisation)",0,1,0.05,0.75);
  root.querySelector(".bsl").append(k1.n,bb.n);
  const chunksEl=root.querySelector(".chunks"),info=root.querySelector(".cinfo"),bres=root.querySelector(".bres"),q=root.querySelector("#bq");
  let chunks=[];
  const tok=s=>s.toLowerCase().match(/[a-z0-9]+/g)||[];
  const esc=s=>s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));
  function chunk(){const S=size.v,O=Math.min(ov.v,S-1);ov.i.max=Math.max(0,Math.min(30,S-1));chunks=[];
    for(let st=0;st<words.length;st+=S-O){chunks.push({st,ws:words.slice(st,st+S)});if(st+S>=words.length)break}
    chunksEl.innerHTML=chunks.map((c,i)=>`<div class="ck" style="--h:${(i*47)%360}"><b>C${i+1}</b> ${c.ws.map((w,j)=>j<O&&i>0?`<mark>${esc(w)}</mark>`:esc(w)).join(" ")}</div>`).join("");
    info.innerHTML=`${words.length} words → <strong>${chunks.length} chunks</strong><br>Highlighted words repeat from the previous chunk (overlap).`;bm25()}
  function bm25(){const docs=chunks.map(c=>tok(c.ws.join(" "))),N=docs.length,avg=docs.reduce((a,d)=>a+d.length,0)/N;
    const qt=[...new Set(tok(q.value))];
    const sc=docs.map((d,i)=>{let s=0;const hits=[];for(const t of qt){const n=docs.filter(x=>x.includes(t)).length;if(!n)continue;const tf=d.filter(x=>x===t).length;if(!tf)continue;
      const idf=Math.log((N-n+.5)/(n+.5)+1);s+=idf*tf*(k1.v+1)/(tf+k1.v*(1-bb.v+bb.v*d.length/avg));hits.push(t)}return {i,s,hits}}).sort((a,b)=>b.s-a.s);
    const mx=sc[0]&&sc[0].s||1;
    bres.innerHTML=qt.length?sc.slice(0,6).map(r=>`<div class="bar${r.s>0&&r===sc[0]?" hot":""}"><span>C${r.i+1}</span><i style="width:${(r.s/mx*100).toFixed(1)}%"></i><b>${f2(r.s)}</b></div><p class="note hitl">${r.hits.length?"matches: "+esc(r.hits.join(", ")):"no query words"}</p>`).join(""):`<p class="note">Type a query.</p>`}
  size.i.addEventListener("input",chunk);ov.i.addEventListener("input",chunk);[k1.i,bb.i].forEach(i=>i.addEventListener("input",bm25));q.addEventListener("input",bm25);
  // vectors
  const svg=root.querySelector(".vfig svg"),vres=root.querySelector(".vres"),norm=root.querySelector("#vn");
  let V={q:[.8,.35],d:[.45,.75]},drag=null,M=null;
  const unit=v=>{const l=Math.hypot(...v)||1;return [v[0]/l,v[1]/l]};
  function vdraw(){const W=svg.clientWidth,H=svg.clientHeight;if(!W)return;const s=Math.min(W,H)/2-24,cx=W/2,cy=H/2;M={s,cx,cy};
    const a=norm.checked?unit(V.q):V.q,b=norm.checked?unit(V.d):V.d,ink=css("--ink"),br=css("--brick"),mu=css("--mute"),hair=css("--hair");
    const P=v=>[cx+v[0]*s,cy-v[1]*s];const [qx,qy]=P(a),[dx,dy]=P(b);
    let g=`<circle cx="${cx}" cy="${cy}" r="${s/2}" fill="none" stroke="${hair}" stroke-dasharray="3 4"/><line x1="${cx-s}" x2="${cx+s}" y1="${cy}" y2="${cy}" stroke="${hair}"/><line y1="${cy-s}" y2="${cy+s}" x1="${cx}" x2="${cx}" stroke="${hair}"/>`;
    g+=`<line x1="${qx}" y1="${qy}" x2="${dx}" y2="${dy}" stroke="${mu}" stroke-dasharray="5 4"/>`;
    g+=`<line x1="${cx}" y1="${cy}" x2="${qx}" y2="${qy}" stroke="${br}" stroke-width="3"/><line x1="${cx}" y1="${cy}" x2="${dx}" y2="${dy}" stroke="${ink}" stroke-width="3"/>`;
    g+=`<circle data-v="q" cx="${qx}" cy="${qy}" r="11" fill="${br}" style="cursor:grab"/><text x="${qx+14}" y="${qy-10}" font-size="14" font-weight="700" fill="${br}">q</text>`;
    g+=`<circle data-v="d" cx="${dx}" cy="${dy}" r="11" fill="${ink}" style="cursor:grab"/><text x="${dx+14}" y="${dy-10}" font-size="14" font-weight="700" fill="${ink}">d</text>`;
    svg.innerHTML=g;
    const dot=a[0]*b[0]+a[1]*b[1],cos=dot/((Math.hypot(...a)*Math.hypot(...b))||1),l2=Math.hypot(a[0]-b[0],a[1]-b[1]);
    vres.innerHTML=`Cosine similarity: <strong>${f2(cos)}</strong><br>Dot product: <strong>${f2(dot)}</strong><br>Euclidean distance (L2): <strong>${f2(l2)}</strong>`+(norm.checked?`<p class="note">With unit-length vectors, cosine equals the dot product, and L2 = √(2 − 2·cos) gives the same ranking.</p>`:`<p class="note">Lengthen d without changing its direction: cosine stays the same, while dot product and distance change.</p>`)}
  const pt=e=>{const r=svg.getBoundingClientRect();return [(e.clientX-r.left-M.cx)/M.s,-(e.clientY-r.top-M.cy)/M.s]};
  svg.addEventListener("pointerdown",e=>{const c=e.target.closest("[data-v]");if(!c)return;drag=c.dataset.v;svg.setPointerCapture(e.pointerId);e.preventDefault()});
  svg.addEventListener("pointermove",e=>{if(!drag||!M)return;let [x,y]=pt(e);x=Math.max(-1,Math.min(1,x));y=Math.max(-1,Math.min(1,y));if(Math.hypot(x,y)<.05)return;V[drag]=[x,y];vdraw()});
  const end=()=>{if(drag&&norm.checked)V[drag]=unit(V[drag]);drag=null};svg.addEventListener("pointerup",end);svg.addEventListener("pointercancel",end);
  norm.onchange=vdraw;
  host.append(root);chunk();onResize(svg,vdraw);
}

window.DEMOS=(o=>{for(const k in o)if(!Array.isArray(o[k]))o[k]=[o[k]];return o})({
  2:{title:"Reparameterization trick",slides:"slide 21",build:vae},
  3:{title:"A tiny GAN with 2 × 2 pixel faces",slides:"slides 16–20",build:gan},
  4:[{title:"Word embeddings: king − man + woman",slides:"slide 13",build:emb},{title:"Self-attention weights",slides:"slides 21–23",build:attn},{title:"Temperature: from probabilities to generated text",src:"A tiny counting model, plus a real small LLM that runs in your browser. Temperature is defined in Lecture 1, slide 26 and used in the Lab 3 notebooks.",build:temp}],
  5:[{title:"Tokenization: BPE and Unigram on a tiny corpus",slides:"slide 8",src:"Built on the “Pug, Hug, Hugs” example from slide 8, with a small corpus of words around “hug”. The Unigram training here is simplified (whole words, hard-EM probabilities, no “▁” space marker), so its vocabulary can differ from what a library such as SentencePiece learns.",build:tokz},{title:"LoRA: how many parameters are trained?",slides:"slides 50–52",build:lora}],
  6:{title:"Chunking, BM25 and vector similarity",slides:"slides 33–52",build:rag},
  7:{title:"Forward diffusion: from image to noise",slides:"slides 17–23",build:fwd}
});
})();
