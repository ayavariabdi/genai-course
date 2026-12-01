/* Slide tutor: answers only from the course slides, using the student's own free API key.
   Providers: Google Gemini (free tier) or OpenRouter (free models). Calls go directly from the
   student's browser to the provider; this website never sees the key. */
(function(){
const $=(s,r=document)=>r.querySelector(s);
const esc=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const LS={get:k=>{try{return localStorage.getItem("gt-"+k)}catch(e){return null}},set:(k,v)=>{try{v==null?localStorage.removeItem("gt-"+k):localStorage.setItem("gt-"+k,v)}catch(e){}}};

const PROVIDERS={
  gemini:{name:"Google Gemini (free tier)",keyUrl:"https://aistudio.google.com/app/apikey",keyHint:"Starts with “AIza…”",
    steps:["Open Google AI Studio (link below) and sign in with a Google account.","Click “Create API key” and copy it.","Paste it here and press Save. Free-tier usage has daily limits; if you hit one, wait or pick a lighter model."],
    note:"On Google's free tier, prompts may be used by Google to improve its products, so never type personal information into the tutor."},
  openrouter:{name:"OpenRouter (free models)",keyUrl:"https://openrouter.ai/keys",keyHint:"Starts with “sk-or-…”",
    steps:["Create a free account at OpenRouter (link below).","Create a key under Keys and copy it.","Paste it here, press Save, then choose a model ending in “(free)”."],
    note:"Free models on OpenRouter have daily limits, and some providers may log prompts. Never type personal information into the tutor."}
};
const LANGS={en:"English",tr:"Türkçe",sv:"Svenska"};
const LEVELS={
  simple:["Very simple","Explain as you would to a student who is new to the topic: plain everyday words, one short everyday analogy, and no formulas unless the formula is on the slide, in which case explain every symbol in words."],
  steps:["Step by step","Explain in short numbered steps that follow the order of the slide. Explain every symbol in any formula and walk through the slide's own example or numbers if it has them."],
  slide:["Close to the slide","Stay close to the slide's own wording and structure. Only clarify what is unclear, briefly."]
};
const QUICK=[["Explain this slide","explain"],["Explain it more simply","Please explain your last answer again, more simply, with an everyday analogy."],["Walk me through the example","Walk me through the example or numbers on this slide step by step."],["What do the symbols mean?","What does each symbol or term on this slide mean?"]];

let st={prov:LS.get("prov")||"gemini",key:LS.get("key")||"",model:LS.get("model")||"",lang:LS.get("lang")||"en",level:LS.get("level")||"simple",remember:!!LS.get("key"),hist:[],busy:false,ctrl:null,models:{}};
let KB=null,IDX=null,COURSE=null;

/* ---------- knowledge base and retrieval (BM25 over slides and readings) ---------- */
const tok=s=>(s.toLowerCase().normalize("NFKD").replace(/[̀-ͯ]/g,"").match(/[a-z0-9]+/g)||[]).filter(w=>w.length>1&&!STOP.has(w));
const STOP=new Set("the a an of to and or in on for is are be by with as at it this that from we can how what why which when does do its into than then their there these those was were will would not but if so our your you i me my".split(" "));
async function loadKB(){
  if(KB) return;
  const [s,c]=await Promise.all([fetch("data/slides.json").then(r=>r.json()),fetch("data/course.json").then(r=>r.json())]);
  KB=s;COURSE=c;
  const docs=KB.map(r=>tok((r.title||"")+" "+(r.title||"")+" "+r.text));
  const df=new Map();docs.forEach(d=>new Set(d).forEach(w=>df.set(w,(df.get(w)||0)+1)));
  IDX={docs,df,N:docs.length,avg:docs.reduce((a,d)=>a+d.length,0)/docs.length};
}
function search(q,lec,k=6){
  const qt=[...new Set(tok(q))];if(!qt.length) return [];
  const {docs,df,N,avg}=IDX,k1=1.2,b=.75;
  return docs.map((d,i)=>{let s=0;for(const t of qt){const n=df.get(t);if(!n)continue;let tf=0;for(const w of d)if(w===t)tf++;if(!tf)continue;
      s+=Math.log((N-n+.5)/(n+.5)+1)*tf*(k1+1)/(tf+k1*(1-b+b*d.length/avg))}
    if(lec&&KB[i].lecture===lec)s*=1.5;return {i,s}}).filter(x=>x.s>0).sort((a,b)=>b.s-a.s).slice(0,k).map(x=>KB[x.i]);
}
const tag=r=>r.source==="extra"?`[L${r.lecture} R${r.page}]`:`[L${r.lecture} S${r.slide}]`;
const lectureTitle=id=>(COURSE.lectures.find(l=>l.id===id)||{}).title||"";
function fmt(r){return `${tag(r)} ${r.source==="extra"?`Reading: “${r.document}”, page ${r.page}`:`Lecture ${r.lecture} (${lectureTitle(r.lecture)}), slide ${r.slide}: ${r.title||""}`}\n${(r.text||"(this slide is mainly a figure)").slice(0,1800)}`}

function buildContext(q,ctx){
  const picked=[],seen=new Set(),add=r=>{if(!r)return;const t=tag(r);if(!seen.has(t)){seen.add(t);picked.push(r)}};
  if(ctx&&ctx.lecture){const n=ctx.slide;
    add(KB.find(r=>!r.source&&r.lecture===ctx.lecture&&r.slide===n));
    add(KB.find(r=>!r.source&&r.lecture===ctx.lecture&&r.slide===n-1));
    add(KB.find(r=>!r.source&&r.lecture===ctx.lecture&&r.slide===n+1));}
  search(q,ctx&&ctx.lecture).forEach(add);
  let out="",used=[];for(const r of picked){const f=fmt(r);if(out.length+f.length>14000)break;out+=f+"\n\n";used.push(r)}
  let nb="";if(ctx&&ctx.lecture){const L=COURSE.lectures.find(l=>l.id===ctx.lecture);if(L&&L.code&&L.code.length)nb=`\nNotebooks for this lecture on the course website: ${L.code.map(c=>`“${c.title}”`).join(", ")}.`}
  return {text:out+nb,used};
}
function systemPrompt(){
  const lang=LANGS[st.lang];
  return `You are a patient teaching assistant for the course “Generative AI” (lecture slides by Dr. Amir Yavariabdi, Blekinge Institute of Technology). Your only job is to make the content of the lecture slides clear to every student, whatever their background.

Rules:
1. Base every explanation only on the SLIDE EXCERPTS in the message (and the slide image, if one is attached). Do not add topics, methods, papers, formulas, numbers or details that are not on the slides. You MAY rephrase in simpler words, define terms that appear on the slides, give a short everyday analogy, and walk through the slide's own examples step by step.
2. If the question is not covered by the excerpts, say so in one sentence and name the closest slides. Do not answer it from general knowledge; further reading is the student's own path.
3. After each sentence or bullet that uses a slide, cite it with its tag exactly as given, for example [L4 S25] or [L2 R3].
4. Level: ${LEVELS[st.level][1]}
5. Write the whole answer in ${lang}. Keep standard technical terms (for example encoder, attention, loss, latent space) in English${st.lang==="en"?"":`, with a short ${lang} translation in parentheses the first time each appears`}.
6. Code: only show or explain code that appears in the slides. Mention a lecture notebook only when the student explicitly asks for code, and then only say that the slides do not contain that code and that the lecture's notebooks may help; never claim a notebook covers a topic.
7. Formulas: copy them as they appear on the slide, written with LaTeX between $…$ (inline) or $$…$$ (on their own line), and explain each symbol in words.
8. Keep it short and clear: short paragraphs or bullets, no long introductions. End with one line that starts with “${{en:"In short:",tr:"Kısaca:",sv:"Kort sagt:"}[st.lang]}”.`;
}

/* ---------- providers ---------- */
async function* sse(resp){const rd=resp.body.getReader(),dec=new TextDecoder();let buf="";
  for(;;){const {value,done}=await rd.read();if(done)break;buf+=dec.decode(value,{stream:true});let i;
    while((i=buf.indexOf("\n"))>=0){const line=buf.slice(0,i).replace(/\r$/,"");buf=buf.slice(i+1);if(line.startsWith("data:"))yield line.slice(5).trim()}}
  if(buf.startsWith("data:"))yield buf.slice(5).trim()}
async function apiError(r){let m="";try{const j=await r.json();m=(j.error&&(j.error.message||j.error.status))||JSON.stringify(j).slice(0,200)}catch(e){m=r.statusText}
  if(r.status===429)return "The free limit for this model has been reached for now. Wait a minute, or choose a lighter model in Settings. ("+m+")";
  if(r.status===400&&/key/i.test(m)||r.status===401||r.status===403)return "The API key was not accepted. Check it in Settings. ("+m+")";
  return `The provider returned an error (${r.status}): ${m}`}
async function listModels(){
  if(st.prov==="gemini"){
    const r=await fetch("https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000&key="+encodeURIComponent(st.key));
    if(!r.ok)throw new Error(await apiError(r));
    const j=await r.json();
    const ms=(j.models||[]).filter(m=>(m.supportedGenerationMethods||[]).includes("generateContent")&&!/tts|image|imagen|live|embed|transcribe|aqa|veo|robotics|computer|audio|native|nano|banana/i.test(m.name))
      .map(m=>({id:m.name.replace(/^models\//,""),label:m.displayName||m.name}));
    const score=id=>{const v=parseFloat((id.match(/(\d+(?:\.\d+)?)/)||[0,0])[1]);return (/flash-lite/.test(id)?2:/flash/.test(id)?1:0)*100+v-(/preview|exp/.test(id)?50:0)+(/latest/.test(id)?0.5:0)};
    ms.sort((a,b)=>score(b.id)-score(a.id));return ms;
  }else{
    const r=await fetch("https://openrouter.ai/api/v1/models");if(!r.ok)throw new Error(await apiError(r));
    const j=await r.json();
    return (j.data||[]).filter(m=>/:free$/.test(m.id)).map(m=>({id:m.id,label:(m.name||m.id).replace(/\s*\(free\)\s*$/i,"")+" (free)",vision:/image/.test(((m.architecture||{}).input_modalities||[]).join(","))}))
      .sort((a,b)=>a.label.localeCompare(b.label));
  }
}
async function slideImage(src){try{const b=await (await fetch(src)).blob();return await new Promise(res=>{const fr=new FileReader();fr.onload=()=>res(String(fr.result).split(",")[1]);fr.readAsDataURL(b)})}catch(e){return null}}
async function* ask(userText,ctxText,img,signal){
  const sys=systemPrompt(),last=`SLIDE EXCERPTS:\n${ctxText||"(no matching slides were found)"}\n\nSTUDENT QUESTION:\n${userText}`;
  const hist=st.hist.slice(-6);
  if(st.prov==="gemini"){
    const contents=hist.map(m=>({role:m.role==="user"?"user":"model",parts:[{text:m.text}]}));
    const parts=[{text:last}];if(img)parts.push({inline_data:{mime_type:"image/jpeg",data:img}});
    contents.push({role:"user",parts});
    const r=await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(st.model)}:streamGenerateContent?alt=sse&key=${encodeURIComponent(st.key)}`,
      {method:"POST",signal,headers:{"Content-Type":"application/json"},body:JSON.stringify({systemInstruction:{parts:[{text:sys}]},contents,generationConfig:{temperature:0.3,maxOutputTokens:2048}})});
    if(!r.ok)throw new Error(await apiError(r));
    for await(const d of sse(r)){let j;try{j=JSON.parse(d)}catch(e){continue}
      if(j.error)throw new Error(j.error.message);
      const ps=(((j.candidates||[])[0]||{}).content||{}).parts||[];for(const p of ps)if(p.text&&!p.thought)yield p.text}
  }else{
    const msgs=[{role:"system",content:sys},...hist.map(m=>({role:m.role==="user"?"user":"assistant",content:m.text}))];
    const vision=(st.models.openrouter||[]).find(m=>m.id===st.model&&m.vision);
    msgs.push({role:"user",content:img&&vision?[{type:"text",text:last},{type:"image_url",image_url:{url:"data:image/jpeg;base64,"+img}}]:last});
    const r=await fetch("https://openrouter.ai/api/v1/chat/completions",{method:"POST",signal,headers:{"Content-Type":"application/json","Authorization":"Bearer "+st.key,"HTTP-Referer":location.origin+location.pathname,"X-Title":"Generative AI course tutor"},
      body:JSON.stringify({model:st.model,messages:msgs,stream:true,temperature:0.3,max_tokens:2048})});
    if(!r.ok)throw new Error(await apiError(r));
    for await(const d of sse(r)){if(d==="[DONE]")break;let j;try{j=JSON.parse(d)}catch(e){continue}
      if(j.error)throw new Error(j.error.message);const t=((j.choices||[])[0]||{}).delta;if(t&&t.content)yield t.content}
  }
}

/* ---------- rendering (safe mini-markdown + slide links) ---------- */
function md(src){
  const blocks=[];let s=String(src).replace(/\$\$([\s\S]+?)\$\$/g,(m,x)=>{blocks.push(`<div class="gt-math" data-tex="${esc(x.trim())}" data-d="1">${esc(x.trim())}</div>`);return `\u0000${blocks.length-1}\u0000`})
    .replace(/\$([^$\n]+?)\$/g,(m,x)=>{blocks.push(`<span class="gt-math" data-tex="${esc(x.trim())}">${esc(x.trim())}</span>`);return `\u0000${blocks.length-1}\u0000`});
  s=s.replace(/```(\w*)\n?([\s\S]*?)(```|$)/g,(m,l,c)=>{blocks.push(`<pre><code>${esc(c.replace(/\n$/,""))}</code></pre>`);return `\u0000${blocks.length-1}\u0000`});
  s=esc(s).replace(/`([^`\n]+)`/g,"<code>$1</code>").replace(/\*\*([^*\n]+)\*\*/g,"<strong>$1</strong>").replace(/(^|[^*])\*([^*\n]+)\*/g,"$1<em>$2</em>");
  s=s.replace(/\[((?:L\d+ [SR]\d+\s*[,;]\s*)+L\d+ [SR]\d+)\]/g,(m,g)=>g.split(/\s*[,;]\s*/).map(x=>"["+x+"]").join(" "));
  s=s.replace(/\[L(\d+) ([SR])(\d+)\]/g,(m,l,k,n)=>`<a class="gt-cite" href="#lecture-${l}" data-l="${l}" data-k="${k}" data-n="${n}">${k==="S"?`L${l} · slide ${n}`:`L${l} · reading p.${n}`}</a>`);
  const lines=s.split("\n"),out=[];let list=null;
  const close=()=>{if(list){out.push(`</${list}>`);list=null}};
  for(const ln of lines){
    let m;
    if((m=ln.match(/^\s*#{1,4}\s+(.*)/))){close();out.push(`<h5>${m[1]}</h5>`)}
    else if((m=ln.match(/^\s*[-*•]\s+(.*)/))){if(list!=="ul"){close();out.push("<ul>");list="ul"}out.push(`<li>${m[1]}</li>`)}
    else if((m=ln.match(/^\s*\d+[.)]\s+(.*)/))){if(list!=="ol"){close();out.push("<ol>");list="ol"}out.push(`<li>${m[1]}</li>`)}
    else if(!ln.trim()){close()}
    else{close();out.push(`<p>${ln}</p>`)}
  }
  close();
  return out.join("").replace(/\u0000(\d+)\u0000/g,(m,i)=>blocks[+i]).replace(/<p>(<pre>[\s\S]*?<\/pre>)<\/p>/g,"$1");
}

let KTX=null;
function katexReady(){if(KTX)return KTX;KTX=new Promise((res,rej)=>{const l=document.createElement("link");l.rel="stylesheet";l.href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css";document.head.append(l);
  const sc=document.createElement("script");sc.src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js";sc.onload=()=>res(window.katex);sc.onerror=()=>rej();document.head.append(sc)});return KTX}
async function renderMath(el){const ms=el.querySelectorAll(".gt-math");if(!ms.length)return;try{const k=await katexReady();ms.forEach(m=>{try{k.render(m.dataset.tex.replace(/&amp;/g,"&"),m,{displayMode:!!m.dataset.d,throwOnError:false})}catch(e){}})}catch(e){}}

/* ---------- UI ---------- */
const ui=document.createElement("div");
ui.innerHTML=`<button class="gt-fab" type="button" aria-haspopup="dialog" aria-controls="gt-panel">Ask the tutor</button>
<aside class="gt-panel" id="gt-panel" role="dialog" aria-label="Slide tutor" hidden>
  <header class="gt-head"><div><strong>Slide tutor</strong><small id="gt-sub"></small></div><button type="button" class="gt-ib" id="gt-new" title="Clear this chat and start again">New chat</button><button type="button" class="gt-ib" id="gt-set" aria-label="Settings">Settings</button><button type="button" class="gt-ib" id="gt-x" aria-label="Close tutor">✕</button></header>
  <section class="gt-settings" id="gt-settings" hidden>
    <h4>1. Your free API key</h4>
    <p class="gt-small">The tutor runs on a free AI service using <b>your own key</b>. The key is sent only from your browser to the provider; this website never receives it.</p>
    <label>Provider<select id="gt-prov">${Object.entries(PROVIDERS).map(([k,p])=>`<option value="${k}">${p.name}</option>`).join("")}</select></label>
    <ol class="gt-steps" id="gt-steps"></ol>
    <p><a id="gt-keyurl" target="_blank" rel="noopener">Get a free key ↗</a></p>
    <label>API key<span class="gt-row"><input id="gt-key" type="password" autocomplete="off" spellcheck="false"><button type="button" class="gt-btn" id="gt-show">Show</button></span></label>
    <label class="gt-chk"><input type="checkbox" id="gt-rem"> Remember the key on this device</label>
    <div class="gt-row"><button type="button" class="gt-btn gt-pri" id="gt-save">Save and load models</button></div>
    <label>Model<select id="gt-model"></select></label>
    <p class="gt-small" id="gt-note"></p>
    <h4>2. How should the tutor explain?</h4>
    <label>Language<select id="gt-lang">${Object.entries(LANGS).map(([k,v])=>`<option value="${k}">${v}</option>`).join("")}</select></label>
    <div class="gt-seg" id="gt-level">${Object.entries(LEVELS).map(([k,v])=>`<button type="button" data-v="${k}">${v[0]}</button>`).join("")}</div>
    <div class="gt-row" style="margin-top:12px"><button type="button" class="gt-btn" id="gt-forget">Forget my key</button><button type="button" class="gt-btn gt-pri" id="gt-done">Done</button></div>
    <p class="gt-msg" id="gt-smsg" aria-live="polite"></p>
  </section>
  <section class="gt-chat" id="gt-chat">
    <div class="gt-log" id="gt-log" aria-live="polite"></div>
    <div class="gt-quick" id="gt-quick"></div>
    <form class="gt-form" id="gt-form"><textarea id="gt-q" rows="2" placeholder="Ask about the slides…" aria-label="Your question"></textarea><button class="gt-btn gt-pri" id="gt-send">Ask</button></form>
    <p class="gt-foot">Answers come only from the course slides and may contain mistakes. Check them against the slides.</p>
  </section>
</aside>`;
document.body.append(ui);
const P=$("#gt-panel"),log=$("#gt-log");
function ctxNow(){return window.GT_CTX?window.GT_CTX():null}
function sub(){const c=ctxNow();$("#gt-sub").textContent=` · ${LANGS[st.lang]} · ${LEVELS[st.level][0]}${c&&c.lecture?` · Lecture ${c.lecture}, slide ${c.slide}`:""}`;
  $("#gt-quick").innerHTML=c&&c.lecture?QUICK.map(([t,q],i)=>`<button type="button" data-i="${i}">${t}</button>`).join(""):"";}
function fillSettings(){
  $("#gt-prov").value=st.prov;$("#gt-key").value=st.key;$("#gt-rem").checked=st.remember;$("#gt-lang").value=st.lang;
  const p=PROVIDERS[st.prov];$("#gt-steps").innerHTML=p.steps.map(s=>`<li>${esc(s)}</li>`).join("");$("#gt-keyurl").href=p.keyUrl;$("#gt-key").placeholder=p.keyHint;$("#gt-note").textContent=p.note;
  $("#gt-level").querySelectorAll("button").forEach(b=>b.classList.toggle("on",b.dataset.v===st.level));
  const ms=st.models[st.prov]||[];$("#gt-model").innerHTML=ms.length?ms.map(m=>`<option value="${esc(m.id)}">${esc(m.label)}</option>`).join(""):(st.model?`<option>${esc(st.model)}</option>`:`<option value="">Save your key to load models</option>`);
  if(st.model)$("#gt-model").value=st.model;
}
function showSettings(on){$("#gt-settings").hidden=!on;$("#gt-chat").hidden=on;if(on)fillSettings()}
function open(){P.hidden=false;document.documentElement.classList.add("gt-open");sub();if(!st.key)showSettings(true);else if(!log.children.length)hello();setTimeout(()=>(st.key?$("#gt-q"):$("#gt-key")).focus(),50)}
function close(){P.hidden=true;document.documentElement.classList.remove("gt-open")}
function hello(){addMsg("bot",md("Hi! I explain the **lecture slides** in simple terms. Open a lecture and press **Explain this slide**, or type a question. I only use what is on the slides, and I show which slides I used.").replace(/^/,""),true)}
function addMsg(who,html,raw){const d=document.createElement("div");d.className="gt-m gt-"+who;d.innerHTML=raw?html:esc(html);log.append(d);log.scrollTop=log.scrollHeight;return d}

$(".gt-fab").onclick=()=>P.hidden?open():close();
$("#gt-x").onclick=close;
$("#gt-new").onclick=()=>{if(st.busy&&st.ctrl)st.ctrl.abort();st.hist=[];log.innerHTML="";showSettings(!st.key);if(st.key)hello();$("#gt-q").value="";$("#gt-q").focus()};
$("#gt-set").onclick=()=>showSettings($("#gt-settings").hidden);
$("#gt-prov").onchange=e=>{st.prov=e.target.value;st.model="";st.key=st.prov===LS.get("prov")?(LS.get("key")||""):"";fillSettings()};
$("#gt-show").onclick=()=>{const k=$("#gt-key");k.type=k.type==="password"?"text":"password";$("#gt-show").textContent=k.type==="password"?"Show":"Hide"};
$("#gt-level").onclick=e=>{const b=e.target.closest("button[data-v]");if(!b)return;st.level=b.dataset.v;LS.set("level",st.level);fillSettings();sub()};
$("#gt-lang").onchange=e=>{st.lang=e.target.value;LS.set("lang",st.lang);sub()};
$("#gt-model").onchange=e=>{st.model=e.target.value;LS.set("model",st.model)};
$("#gt-save").onclick=async()=>{
  st.key=$("#gt-key").value.trim();st.remember=$("#gt-rem").checked;LS.set("prov",st.prov);
  if(st.remember)LS.set("key",st.key);else LS.set("key",null);
  if(!st.key){$("#gt-smsg").textContent="Paste your key first.";return}
  $("#gt-smsg").textContent="Checking the key and loading models…";
  try{const ms=await listModels();st.models[st.prov]=ms;if(!ms.length)throw new Error("No suitable models were found for this key.");
    if(!ms.some(m=>m.id===st.model))st.model=ms[0].id;LS.set("model",st.model);fillSettings();
    $("#gt-smsg").textContent=`Key works. ${ms.length} models available; “${ms[0].label}” is selected. Press Done to start.`}
  catch(e){$("#gt-smsg").textContent=e.message||String(e)}};
$("#gt-forget").onclick=()=>{st.key="";st.model="";LS.set("key",null);LS.set("model",null);fillSettings();$("#gt-smsg").textContent="Your key was removed from this device."};
$("#gt-done").onclick=()=>{if(!st.key){$("#gt-smsg").textContent="Add a key first, or close the tutor.";return}if(!st.model){st.model=$("#gt-model").value}showSettings(false);sub();if(!log.children.length)hello()};
$("#gt-quick").onclick=e=>{const b=e.target.closest("button[data-i]");if(!b)return;const [t,q]=QUICK[+b.dataset.i];send(q==="explain"?null:q,t)};
$("#gt-form").onsubmit=e=>{e.preventDefault();if(st.busy){st.ctrl&&st.ctrl.abort();return}const q=$("#gt-q").value.trim();if(q){$("#gt-q").value="";send(q)}};
$("#gt-q").addEventListener("keydown",e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();$("#gt-form").requestSubmit()}});
log.addEventListener("click",e=>{const a=e.target.closest("a.gt-cite");if(!a)return;e.preventDefault();
  if(a.dataset.k==="S"&&window.GT_GO){window.GT_GO(+a.dataset.l,+a.dataset.n);if(innerWidth<760)close()}
  else{location.hash="lecture-"+a.dataset.l}});
document.addEventListener("keydown",e=>{if(e.key==="Escape"&&!P.hidden)close()});
window.addEventListener("hashchange",()=>{if(!P.hidden)sub()});

async function send(question,label){
  if(!st.key||!st.model){showSettings(true);return}
  const c=ctxNow();
  if(!question){if(!c||!c.lecture){addMsg("bot","Open a lecture first, then press “Explain this slide”.");return}
    question=`Explain slide ${c.slide} of Lecture ${c.lecture} (“${c.title}”) so that it becomes clear.`}
  addMsg("user",label||question);
  const bot=addMsg("bot","",true);bot.innerHTML='<span class="gt-dots">Reading the slides…</span>';
  st.busy=true;st.ctrl=new AbortController();$("#gt-send").textContent="Stop";
  let full="";
  try{
    await loadKB();
    const {text,used}=buildContext(question+" "+(st.hist.slice(-2).map(m=>m.text).join(" ")),c);
    const img=c&&c.lecture&&c.img?await slideImage(c.img):null;
    for await(const t of ask(question,text,img,st.ctrl.signal)){full+=t;bot.innerHTML=md(full);log.scrollTop=log.scrollHeight}
    if(!full.trim())full="I could not produce an answer. Try again, or choose another model in Settings.";
    bot.innerHTML=md(full);renderMath(bot);
    const cited=new Set((full.match(/\[L\d+ [SR]\d+\]/g)||[]));
    const src=used.filter(r=>cited.has(tag(r)));
    if(src.length){const s=document.createElement("div");s.className="gt-src";s.innerHTML="Sources: "+md(src.map(tag).join(" ")).replace(/^<p>|<\/p>$/g,"");bot.append(s)}
    st.hist.push({role:"user",text:question},{role:"model",text:full});
  }catch(e){
    if(e.name==="AbortError"){bot.innerHTML=md(full+"\n\n*(stopped)*")}
    else{bot.innerHTML=`<p class="gt-err">${esc(e.message||String(e))}</p>`;if(/key/i.test(e.message||""))setTimeout(()=>showSettings(true),1200)}
  }
  st.busy=false;st.ctrl=null;$("#gt-send").textContent="Ask";log.scrollTop=log.scrollHeight;
}
window.Tutor={open,explainSlide:()=>{open();if(st.key&&st.model){showSettings(false);send(null,"Explain this slide")}}};
})();
 
