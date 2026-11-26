// Upscale Studio — AI image & video enhancer (100% local, ESRGAN via tfjs)
import { Upscaler, x2, x3, x4, tf,
  Input, Output, BlobSource, BufferTarget, Mp4OutputFormat, CanvasSource,
  VideoSampleSink, ALL_FORMATS, canEncodeVideo, QUALITY_HIGH } from './upscale-engine.js';
import { zipSync } from './zip.js';

const MODELS = {2:x2,3:x3,4:x4};
let upscalers = {};
function getUpscaler(scale){ if(!upscalers[scale]) upscalers[scale]=new Upscaler({model:MODELS[scale]}); return upscalers[scale]; }

// tfjs stitches the upscaled patches back together with concat, and that shader can only
// sample MAX_TEXTURE_IMAGE_UNITS textures (16 on most GPUs). Too many patches per row =
// "Failed to compile fragment shader". So size the patch to the image, not the other way round.
const MAX_TILES = 8;
function pickPatch(w,h){
  const ps = Math.ceil(Math.max(w,h)/MAX_TILES/32)*32;
  return Math.max(64, Math.min(512, ps));
}
// A failed WebGL program poisons the context — every later upscale fails instantly until
// the backend is rebuilt. Throw the cached models away and stand a fresh context up.
async function resetBackend(){
  try{
    for(const k in upscalers) await upscalers[k].dispose?.().catch(()=>{});
    upscalers = {};
    tf.disposeVariables(); tf.removeBackend('webgl');
    await tf.setBackend('webgl'); await tf.ready();
  }catch(e){ console.warn('backend reset failed',e); }
}
const MAX_DIM = 16384;   // WebGL/canvas ceiling

// Never materialise a whole big result at once. A 35MP tensor → int32 copy → ImageData → canvas
// is ~700MB of peak allocation, and Chrome answers by handing back a BLANK canvas rather than
// throwing. Write the tensor into the canvas in horizontal bands instead: peak cost is one band.
async function tensorToCanvas(t, cv){
  const [h,w]=t.shape; cv.width=w; cv.height=h;
  const ctx=cv.getContext('2d'); const BAND=512;
  const tmp=el('canvas'); tmp.width=w;
  for(let y=0;y<h;y+=BAND){
    const rows=Math.min(BAND,h-y);
    const band=tf.tidy(()=>tf.cast(tf.clipByValue(t.slice([y,0,0],[rows,w,3]),0,255),'int32'));
    tmp.height=rows;
    await tf.browser.toPixels(band,tmp); band.dispose();
    ctx.drawImage(tmp,0,y);
    await new Promise(r=>setTimeout(r,0));   // yield so the tab stays responsive
  }
  tmp.width=tmp.height=0;
}
// Chrome fails big canvases silently, so verify we actually got pixels instead of a black slab.
function looksBlank(cv){
  const ctx=cv.getContext('2d');
  const pts=[[.25,.25],[.5,.5],[.75,.35],[.35,.75],[.6,.8]];
  return pts.every(([fx,fy])=>{
    const d=ctx.getImageData(Math.floor(cv.width*fx),Math.floor(cv.height*fy),1,1).data;
    return d[3]===0 || (d[0]<3&&d[1]<3&&d[2]<3);
  });
}

const $=(id)=>document.getElementById(id);
const el=(t,c)=>{const e=document.createElement(t); if(c)e.className=c; return e;};
const els={};
['dropZone','fileInput','browseBtn','sampleBtn','sampleVidBtn','viewer','vhName','viewModes','compare','cmpClip','cmpHandle',
 'beforeImg','afterImg','sideBySide','sbsBefore','sbsAfter','resultOnly','resultImg','videoCompare','vidBefore','vidAfter',
 'progOverlay','vpFg','vpPct','vpLabel','vpHint','controls','scaleSeg','dimChip','vidWarn','playBothBtn','downloadBtn',
 'queue','queueEmpty','queueStat','addMoreBtn','downloadAllBtn','clearBtn','themeToggle','toast','veil','veilText'
].forEach(id=>els[id]=$(id));

let items=[], activeId=null, idc=0, scale=2, videoEngineWarm=false;

// helpers
function toast(m){els.toast.textContent=m;els.toast.classList.add('show');clearTimeout(toast._t);toast._t=setTimeout(()=>els.toast.classList.remove('show'),2600);}
function showVeil(t){els.veilText.textContent=t||'Working…';els.veil.classList.remove('hidden');}
function hideVeil(){els.veil.classList.add('hidden');}
const loadImg=(src)=>new Promise((res,rej)=>{const i=new Image();i.crossOrigin='anonymous';i.onload=()=>res(i);i.onerror=rej;i.src=src;});
const active=()=>items.find(x=>x.id===activeId);
const isVideoFile=(f)=>/^video\//.test(f.type)||/\.(mp4|webm|mov|m4v)$/i.test(f.name);
const canvasBlob=(c)=>new Promise(r=>c.toBlob(r,'image/png'));

// ---------- ingest ----------
async function addFiles(list){
  const files=[...list].filter(f=>/image\/(png|jpe?g|webp)/.test(f.type)||isVideoFile(f));
  if(!files.length){ toast('Choose images (PNG/JPG/WebP) or video (MP4/WebM/MOV).'); return; }
  for(const file of files){
    const id=++idc,kind=isVideoFile(file)?'video':'image',beforeURL=URL.createObjectURL(file);
    const item={id,name:file.name,kind,file,beforeURL,outURL:null,outImg:null,status:'pending',progress:0,scale};
    items.push(item); renderQueue();
    if(activeId===null) activeId=id;
    if(kind==='video') processVideo(item); else processImage(item);
  }
  showViewerFor(activeId); updateGlobalButtons();
}

async function processImage(item){
  item.status='processing'; item.progress=0; item.progLabel='Enhancing…'; renderQueue();
  if(item.id===activeId) showViewerFor(item.id);
  try{
    await tf.ready();
    const img=await loadImg(item.beforeURL);
    item.inW=img.naturalWidth; item.inH=img.naturalHeight; item.scale=scale;
    if(img.naturalWidth*scale>MAX_DIM || img.naturalHeight*scale>MAX_DIM)
      throw new Error(`Too large for ${scale}× — try a smaller scale.`);
    // tensor output, not base64 — a data URL for a 35MP result is a ~100MB string built
    // synchronously on the main thread and freezes the tab. Canvas → blob is seconds faster.
    const run=(ps)=>getUpscaler(scale).upscale(img,{output:'tensor',patchSize:ps,padding:6,
      progress:(r)=>{ item.progress=r; item.progLabel='Enhancing…'; if(item.id===activeId) updateProgress(item); }});
    const ps=pickPatch(img.naturalWidth,img.naturalHeight);
    let t;
    try{ t=await run(ps); }
    catch(e){ console.warn('upscale failed at patchSize',ps,'— retrying larger',e);
      await resetBackend(); t=await run(Math.min(512,ps*2)); }
    item.progLabel='Writing image…'; if(item.id===activeId) updateProgress(item);
    const cv=el('canvas');
    try{ await tensorToCanvas(t,cv); } finally { t.dispose(); }
    const mp=(cv.width*cv.height)/1e6;
    if(looksBlank(cv)) throw new Error(`Ran out of room at ${Math.round(mp)}MP — try a lower scale.`);
    // PNG of a 35MP photo is ~100MB and the encode alone can blow the tab up; JPEG above 24MP.
    item.outExt = mp>24 ? 'jpg' : 'png';
    item.outBlob=await new Promise(r=>cv.toBlob(r, mp>24?'image/jpeg':'image/png', 0.95));
    if(!item.outBlob) throw new Error('Could not encode the result — try a lower scale.');
    item.outURL=URL.createObjectURL(item.outBlob);
    item.outImg=await loadImg(item.outURL);
    item.outW=cv.width; item.outH=cv.height;
    cv.width=cv.height=0;
    item.status='done'; item.progress=1;
  }catch(err){ console.error(err); item.status='error'; item.error=String(err&&err.message||err).slice(0,90);
    await resetBackend(); toast(`${item.name} failed — ${item.error}`); }
  renderQueue(); updateGlobalButtons();
  if(item.id===activeId) showViewerFor(item.id);
}

// ---------- VIDEO upscaling ----------
async function processVideo(item){
  item.status='processing'; item.progress=0; item.progLabel='Reading video…'; renderQueue();
  if(item.id===activeId) showViewerFor(item.id);
  const vscale = Math.min(scale,2); item.scale=vscale;   // cap video at 2x for practicality
  try{
    await tf.ready();
    const input=new Input({source:new BlobSource(item.file),formats:ALL_FORMATS});
    const track=await input.getPrimaryVideoTrack();
    if(!track) throw new Error('No video track found');
    const W=track.displayWidth||track.codedWidth, H=track.displayHeight||track.codedHeight;
    if(W*vscale>MAX_DIM || H*vscale>MAX_DIM) throw new Error('Video resolution too high to upscale.');
    const stats=await track.computePacketStats?.(120).catch(()=>null);
    const fr=(stats&&stats.averagePacketRate)|| (await track.getPacketStats?.().then(s=>s?.averagePacketRate).catch(()=>null)) || 30;
    const dur=await track.computeDuration({skipLiveWait:true}).catch(()=>null);
    const total=stats?.packetCount || (dur?Math.round(dur*fr):0) || 0;
    item.inW=W; item.inH=H;
    const outW=W*vscale, outH=H*vscale;
    if(!(await canEncodeVideo('avc',{width:outW,height:outH}))) throw new Error('Browser can’t encode H.264 — use Chrome/Edge.');

    const srcCanvas=el('canvas'); srcCanvas.width=W; srcCanvas.height=H; const sctx=srcCanvas.getContext('2d');
    const outCanvas=el('canvas'); outCanvas.width=outW; outCanvas.height=outH;
    const output=new Output({format:new Mp4OutputFormat({fastStart:'in-memory'}),target:new BufferTarget()});
    const source=new CanvasSource(outCanvas,{codec:'avc',bitrate:QUALITY_HIGH});
    output.addVideoTrack(source,{frameRate:fr});
    await output.start();
    const u=getUpscaler(vscale); const vps=pickPatch(W,H);
    const sink=new VideoSampleSink(track); const fb=1/(fr||30);
    let n=0,last=-1,first=null;
    item.progLabel='Enhancing frames…';
    for await (const sample of sink.samples()){
      if(first===null) first=sample.timestamp;
      let ts=Math.max(0,sample.timestamp-first); if(ts<=last) ts=last+fb;
      const d=(Number.isFinite(sample.duration)&&sample.duration>0)?sample.duration:fb;
      try{ sample.draw(sctx,0,0,W,H); }finally{ sample.close(); }
      const t=await u.upscale(srcCanvas,{output:'tensor',patchSize:vps,padding:6});
      // ESRGAN returns float32 in 0–255; toPixels needs float [0,1] or int32 [0,255]
      const px=tf.tidy(()=>tf.cast(tf.clipByValue(t,0,255),'int32'));
      t.dispose();
      await tf.browser.toPixels(px, outCanvas); px.dispose();
      await source.add(ts,d); last=ts; n++;
      item.progress = total? Math.min(0.99,n/total) : Math.min(0.99, n/300);
      if(item.id===activeId) updateProgress(item); if(n%3===0) renderQueue();
    }
    await output.finalize();
    const blob=new Blob([output.target.buffer],{type:'video/mp4'});
    item.outBlob=blob; item.outURL=URL.createObjectURL(blob);
    item.outW=outW; item.outH=outH; item.frames=n;
    item.status='done'; item.progress=1;
    input.dispose?.();
  }catch(err){ console.error(err); item.status='error'; item.error=String(err&&err.message||err).slice(0,100);
    await resetBackend(); toast(`${item.name} failed — ${item.error}`); }
  renderQueue(); updateGlobalButtons();
  if(item.id===activeId) showViewerFor(item.id);
}

function updateProgress(item){ const C=2*Math.PI*52,p=item.progress||0;
  els.vpFg.style.strokeDashoffset=String(C*(1-p)); els.vpPct.textContent=Math.round(p*100)+'%';
  els.vpLabel.textContent=item.progLabel||'Processing…';
  els.vpHint.textContent = item.kind==='video' ? 'Upscaling each frame — this takes a while for video.' : 'Runs privately on your device.'; }

// ---------- viewer ----------
function showDim(it){
  if(!it.inW){ els.dimChip.textContent='—'; return; }
  if(it.outW) els.dimChip.innerHTML=`${it.inW}×${it.inH} → <b>${it.outW}×${it.outH}</b> · ${it.scale}×`;
  else els.dimChip.innerHTML=`${it.inW}×${it.inH} · ${it.scale||scale}×`;
}
function showViewerFor(id){
  const it=items.find(x=>x.id===id); if(!it) return;
  els.dropZone.classList.add('hidden'); els.viewer.classList.remove('hidden');
  els.vhName.textContent=it.name;
  const isVid=it.kind==='video', processing=(it.status==='processing'||it.status==='pending');
  els.progOverlay.classList.toggle('hidden',!processing);
  if(processing) updateProgress(it);
  els.viewModes.classList.toggle('hidden',isVid);
  els.compare.classList.toggle('hidden',isVid||processing);
  els.sideBySide.classList.add('hidden'); els.resultOnly.classList.add('hidden');
  els.videoCompare.classList.toggle('hidden',!(isVid&&it.outURL));
  els.playBothBtn.classList.toggle('hidden',!(isVid&&it.outURL));
  els.vidWarn.classList.toggle('hidden',!isVid);
  els.downloadBtn.textContent=isVid?'Download MP4':`Download ${(it.outExt||'png').toUpperCase()}`;
  els.downloadBtn.classList.toggle('hidden',!it.outURL);
  showDim(it);
  if(isVid){ els.vidBefore.src=it.beforeURL; if(it.outURL) els.vidAfter.src=it.outURL; }
  else {
    [...els.viewModes.children].forEach((x,i)=>x.classList.toggle('active',i===0));
    els.beforeImg.src=it.beforeURL;
    const after=it.outURL||it.beforeURL;
    els.afterImg.src=after; els.sbsBefore.src=it.beforeURL; els.sbsAfter.src=after; els.resultImg.src=after;
    setSlider(50);
  }
}
els.viewModes.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;
  [...els.viewModes.children].forEach(x=>x.classList.toggle('active',x===b));
  const m=b.dataset.mode; els.compare.classList.toggle('hidden',m!=='slider');
  els.sideBySide.classList.toggle('hidden',m!=='side'); els.resultOnly.classList.toggle('hidden',m!=='result');});

// slider
function setSlider(p){p=Math.max(0,Math.min(100,p));els.cmpClip.style.width=p+'%';els.cmpHandle.style.left=p+'%';}
(function(){let d=false;const pct=x=>{const r=els.compare.getBoundingClientRect();return (x-r.left)/r.width*100;};
  const dn=()=>d=true,up=()=>d=false;
  els.cmpHandle.addEventListener('mousedown',dn);
  els.compare.addEventListener('mousedown',e=>{setSlider(pct(e.clientX));dn();});
  window.addEventListener('mouseup',up);window.addEventListener('mousemove',e=>{if(d)setSlider(pct(e.clientX));});
  els.cmpHandle.addEventListener('touchstart',dn,{passive:true});window.addEventListener('touchend',up);
  window.addEventListener('touchmove',e=>{if(d&&e.touches[0])setSlider(pct(e.touches[0].clientX));},{passive:true});})();

// scale selector
els.scaleSeg.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;
  scale=+b.dataset.s; [...els.scaleSeg.children].forEach(x=>x.classList.toggle('active',x===b));
  const it=active(); if(it && it.status!=='processing'){ if(it.kind==='image') processImage(it); else processVideo(it); }
  else if(it) showDim(it); });

// play both videos
els.playBothBtn.addEventListener('click',()=>{ const playing=!els.vidAfter.paused;
  if(playing){els.vidBefore.pause();els.vidAfter.pause();els.playBothBtn.textContent='▶ Play both';}
  else{els.vidBefore.currentTime=els.vidAfter.currentTime=0;els.vidBefore.play();els.vidAfter.play();els.playBothBtn.textContent='⏸ Pause';}});

// ---------- queue ----------
const STATUS={pending:{c:'s-pending',t:'Queued'},processing:{c:'s-processing',t:'Processing…'},done:{c:'s-done',t:'Enhanced'},error:{c:'s-error',t:'Failed'}};
function renderQueue(){
  els.queueStat.textContent=`${items.length} file${items.length!==1?'s':''}`;
  els.queueEmpty.classList.toggle('hidden',items.length>0);
  [...els.queue.querySelectorAll('.qitem')].forEach(n=>n.remove());
  for(const it of items){ const s=STATUS[it.status];
    const st=it.status==='processing'?`${it.progLabel||'Processing'} ${Math.round((it.progress||0)*100)}%`
      :(it.status==='error'&&it.error?`Failed — ${it.error}`:s.t);
    const thumb=it.kind==='video'?`<div class="qthumb qthumb-vid" style="display:grid;place-items:center;font-size:22px">🎬</div>`
      :`<img class="qthumb" src="${it.outURL||it.beforeURL}" alt="">`;
    const row=el('div','qitem'+(it.id===activeId?' active':''));
    row.innerHTML=`${thumb}<div class="qmeta"><div class="qname">${esc(it.name)}</div>
      <div class="qstatus"><span class="s-dot ${s.c}"></span>${st}</div></div>
      ${it.outURL?'<button class="qdl" title="Download">⤓</button>':''}`;
    row.addEventListener('click',e=>{if(e.target.classList.contains('qdl')){downloadItem(it);return;}
      activeId=it.id;renderQueue();showViewerFor(it.id);});
    els.queue.appendChild(row);}
}
const esc=s=>s.replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

// ---------- downloads ----------
function downloadItem(it){ if(!it.outURL)return; const a=el('a'); a.href=it.outURL;
  const base=it.name.replace(/\.(\w+)$/,''); a.download=it.kind==='video'?`${base}_${it.scale}x.mp4`:`${base}_${it.scale}x.${it.outExt||'png'}`; a.click(); }
els.downloadBtn.addEventListener('click',()=>{const it=active();if(it)downloadItem(it);});
els.downloadAllBtn.addEventListener('click',async()=>{
  const done=items.filter(x=>x.outURL); if(!done.length)return;
  showVeil(`Packaging ${done.length} files…`);
  try{ const files={};
    for(const it of done){ let buf;
      if(it.kind==='video'){ buf=new Uint8Array(await it.outBlob.arrayBuffer()); files[`${it.name.replace(/\.(\w+)$/,'')}_${it.scale}x.mp4`]=[buf,{level:0}]; }
      else { const b=it.outBlob||await (await fetch(it.outURL)).blob(); buf=new Uint8Array(await b.arrayBuffer()); files[`${it.name.replace(/\.(\w+)$/,'')}_${it.scale}x.${it.outExt||'png'}`]=[buf,{level:0}]; } }
    const zipped=zipSync(files); const url=URL.createObjectURL(new Blob([zipped],{type:'application/zip'}));
    const a=el('a'); a.href=url; a.download='upscale-studio.zip'; a.click(); setTimeout(()=>URL.revokeObjectURL(url),5000);
    toast(`Zipped ${done.length} files ✓`);
  }catch(e){ console.error(e); toast('ZIP failed — download individually.'); }
  hideVeil();
});
function updateGlobalButtons(){els.downloadAllBtn.disabled=!items.some(x=>x.outURL);}

// clear
els.clearBtn.addEventListener('click',()=>{ items.forEach(it=>{URL.revokeObjectURL(it.beforeURL);it.outURL&&URL.revokeObjectURL(it.outURL);});
  items=[];activeId=null;renderQueue();updateGlobalButtons(); els.viewer.classList.add('hidden');els.dropZone.classList.remove('hidden'); });

// drop / browse / paste
['dragenter','dragover'].forEach(ev=>els.dropZone.addEventListener(ev,e=>{e.preventDefault();els.dropZone.classList.add('drag');}));
['dragleave','drop'].forEach(ev=>els.dropZone.addEventListener(ev,e=>{e.preventDefault();els.dropZone.classList.remove('drag');}));
els.dropZone.addEventListener('drop',e=>addFiles(e.dataTransfer.files));
window.addEventListener('dragover',e=>e.preventDefault());
window.addEventListener('drop',e=>{if(!els.viewer.classList.contains('hidden')){e.preventDefault();addFiles(e.dataTransfer.files);}});
els.browseBtn.addEventListener('click',()=>els.fileInput.click());
els.addMoreBtn.addEventListener('click',()=>els.fileInput.click());
els.fileInput.addEventListener('change',e=>{addFiles(e.target.files);e.target.value='';});
window.addEventListener('paste',e=>{const f=[...(e.clipboardData?.files||[])];if(f.length)addFiles(f);});

// samples
async function loadSample(url,name,type){ try{const r=await fetch(url);const b=await r.blob();
  addFiles([new File([b],name,{type:b.type||type})]);}catch(e){toast('Sample not found.');} }
els.sampleBtn.addEventListener('click',()=>loadSample('samples/sample.jpg','sample.jpg','image/jpeg'));
els.sampleVidBtn.addEventListener('click',()=>loadSample('samples/sample.mp4','sample.mp4','video/mp4'));

// theme
function setTheme(t){document.documentElement.setAttribute('data-theme',t);els.themeToggle.textContent=t==='dark'?'🌙':'☀️';try{localStorage.setItem('up-theme',t);}catch{}}
els.themeToggle.addEventListener('click',()=>setTheme(document.documentElement.getAttribute('data-theme')==='dark'?'light':'dark'));
try{setTheme(localStorage.getItem('up-theme')||(matchMedia('(prefers-color-scheme: light)').matches?'light':'dark'));}catch{setTheme('dark');}

renderQueue();
console.log('%cUpscale Studio ready','color:#8b5cf6;font-weight:bold');
