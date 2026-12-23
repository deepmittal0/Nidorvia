const $=s=>document.querySelector(s), canvas=$('canvas'),ctx=canvas.getContext('2d'), modal=$('dialog'), art=$('article')
const topics=[
['Medical Imaging','Retinal imaging · MRI · Skin · Chest X-ray · Segmentation','The chest X-ray classifier reached 85.26% balanced accuracy on 624 held-out images. Retinal grading reached 36.98% on 400 images. The MRI baseline reached 28.41% across four labels. These experiments cannot establish diagnostic performance.','Retinal photograph, animated crop. DeepDRiD via RetinaMNIST.','eye brain alzheimer tumor tumour pneumonia lung cancer lesion body retina scan cnn'],
['Heart, Breathing and Voice','ECG · Respiratory sounds · Cough · Speech','A binary heartbeat classifier reached 87.76% balanced accuracy across 11,844 held-out beats. The anomaly score had an ROC AUC of 0.56. A separate voice experiment grouped recordings by inferred speaker and reached 62.61% balanced accuracy.','Five seconds from MIT-BIH Arrhythmia Database record 100, MLII, repeated in perspective. Moody & Mark, PhysioNet.','pulse parkinson audio covid heartbeat arrhythmia'],
['Lab and Pathology','Malaria · Blood tests · Lab reports','The cell-image model reached 90.80% balanced accuracy on 2,000 held-out images. The class numbers have no verified clinical mapping. The local report tool flags values against supplied reference intervals. Bloodstain age remains a literature reference.','Illustration of red blood cells in motion. No microscopy footage or measured flow.','bloodstain red cells laboratory explainer flagger'],
['Patient Care and Health Analytics','Appointments · Diabetes · Symptom checklist','Of 8,355 appointments held out by date, 9.62% were missed. The prediction model reached 0.7706 ROC AUC and 0.2293 average precision. The checklist organizes information for review. It cannot determine urgency.','Each orange point represents one missed visit per thousand, rounded to 96. Aggregate visualization based on the Tim Kong appointment dataset.','no-show no show scheduling triage multi disease'],
['Medical AI Tools and Datasets','pydicom · MONAI · MedMNIST','A segmentation experiment trained on 64 synthetic images and scored 0.9296 Dice on eight held-out synthetic examples. This measures overlap with generated masks. Performance on real anatomy is unknown.','Chest radiograph, colorized animated crop. Kermany et al. via PneumoniaMNIST. The scanning light is decorative.','dicom framework segmentation python']
]
const bone=new Image();bone.src='axis.webp'
let width,height,dpr,t=0,inside=false,paused=matchMedia('(prefers-reduced-motion: reduce)').matches,index=0,pos=0,zoom=0,mx=0,my=0,last=0,startY=0,startX=0,lock=0,drag=false
const tabs=[],cards=[],videos=[]
topics.forEach(([title],i)=>{
 const b=document.createElement('button'),card=document.createElement('button')
 b.textContent=title;b.onclick=()=>select(i);$('#tabs').append(b);tabs.push(b)
 card.className='card';card.innerHTML='<video muted playsinline loop preload="none" poster="'+i+'.jpg" src="'+i+'.mp4"></video><div><small>NIDORVIA / 0'+(i+1)+'</small>'+title+'</div>'
 card.onclick=()=>{if(!drag)index===i?detail(i):select(i)}
 $('#deck').append(card);cards.push(card);videos.push(card.firstChild)
})
function play(){
 videos.forEach((v,i)=>{
  if(inside&&!modal.open&&!paused&&!document.hidden&&i===index){v.muted=true;v.play().catch(()=>{})}else v.pause()
 })
}
function select(i){
 index=(i+5)%5
 tabs.forEach((b,k)=>b.setAttribute('aria-current',k===index))
 $('#count').textContent='0'+(index+1)+' / 05'
 $('output').textContent=''
 play()
}
function enter(on=true){
 inside=on;document.body.classList.toggle('inside',on)
 $('#entry').inert=on;$('#atlas').hidden=!on
 if(paused)zoom=+on
 select(on?index:0)
}
$('#work').onclick=$('#entry').onclick=()=>enter()
$('#home').onclick=()=>enter(false)
$('#next').onclick=()=>select(index+1);$('#prev').onclick=()=>select(index-1)
function detail(i){
 const [title,list,report,credit]=topics[i]
 let link=i===1?'<a href="https://physionet.org/content/mitdb/1.0.0/">PhysioNet · ODC-By</a>':i===0||i===4?'<a href="https://medmnist.com/">MedMNIST v2, Yang et al.</a> · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>':''
 art.innerHTML='<video controls playsinline muted loop '+(paused?'':'autoplay')+' poster="'+i+'.jpg" src="'+i+'.mp4"></video><h2>'+title+'</h2>'+list+'<p>'+report+'</p><footer>'+credit+' '+link+'</footer>'
 show()
}
function show(){modal.showModal();modal.scrollTop=0;play()}
$('#about').onclick=()=>{
 art.innerHTML='<h2>About Nidorvia</h2><p>Nidorvia is a research atlas by Deep Mittal. Explore five collections of medical machine learning experiments. Each card opens a short film and saved results from the local research project.</p><p>Swipe or use the arrow keys to rotate. Search by keyword, such as ECG or MRI. The search runs on this device.</p><footer>Research use only. No patient uploads, live diagnoses or treatment recommendations. Visual interaction inspired by <a href="https://activetheory.net/work">Active Theory</a>. Typeface <a href="OFL.txt">Chakra Petch</a>.</footer>'
 show()
}
$('#close').onclick=()=>modal.close()
modal.onclick=e=>{if(e.target===modal)modal.close()}
modal.onclose=()=>{art.replaceChildren();play()}
$('form').onsubmit=e=>{
 e.preventDefault()
 const words=$('input').value.toLowerCase().match(/[a-z0-9]+/g)||[]
 const scores=topics.map(row=>words.filter(w=>w.length>1&&!['the','is','what','me','about','and','for','how','of','in','does','do','you','to','show'].includes(w)&&row.join(' ').toLowerCase().split(/[^a-z0-9]+/).includes(w)).length)
 if(Math.max(...scores)){select(scores.indexOf(Math.max(...scores)));detail(index)}
 else $('output').textContent='Try MRI, ECG, malaria, diabetes or MONAI.'
}
function pause(){ $('#pause').textContent=paused?'▶':'II';$('#pause').setAttribute('aria-label',paused?'Resume motion':'Pause motion');play() }
$('#pause').onclick=()=>{paused=!paused;pause()}
pause();document.onvisibilitychange=play
function step(delta){
 if(modal.open)return
 if(!inside)enter()
 else select(index+delta)
}
addEventListener('wheel',e=>{if(performance.now()>lock&&Math.abs(e.deltaY)>8){step(Math.sign(e.deltaY));lock=performance.now()+650}})
addEventListener('keydown',e=>{
 if(modal.open||e.target.tagName==='INPUT')return
 if(e.key==='Escape')enter(false)
 if(['ArrowRight','ArrowDown'].includes(e.key))step(1)
 if(['ArrowLeft','ArrowUp'].includes(e.key))step(-1)
 if(e.key==='Enter'&&e.target===document.body)inside?detail(index):enter()
})
addEventListener('pointermove',e=>{mx=e.clientX/width-.5;my=e.clientY/height-.5})
addEventListener('touchstart',e=>{drag=false;startX=e.touches[0].clientX;startY=e.touches[0].clientY},{passive:true})
addEventListener('touchend',e=>{
 const x=startX-e.changedTouches[0].clientX,y=startY-e.changedTouches[0].clientY
 if(!modal.open&&Math.max(Math.abs(x),Math.abs(y))>42){drag=true;step(Math.sign(Math.abs(x)>Math.abs(y)?x:y));setTimeout(()=>drag=false,350)}
},{passive:true})
function size(){
 width=innerWidth;height=innerHeight;dpr=Math.min(devicePixelRatio,1.6)
 canvas.width=width*dpr;canvas.height=height*dpr;ctx.scale(dpr,dpr)
}
size();addEventListener('resize',size)
const dust=Array.from({length:2450},()=>[Math.random(),Math.random(),Math.random(),Math.random()])
function frame(now){
 requestAnimationFrame(frame)
 if(now-last<16||modal.open)return
 const dt=Math.min(55,now-last);last=now
 if(!paused)t+=dt*.001
 const k=paused?1:1-Math.exp(-dt/150)
 zoom+=(+inside-zoom)*k
 pos+=((index-pos+52.5)%5-2.5)*k
 const W=width,H=height,L=Math.min(W*.52,H*.42),mid=W/2+(paused?0:mx*19),burst=4*zoom*(1-zoom)
 ctx.clearRect(0,0,W,H)
 ctx.globalCompositeOperation='lighter'
 function light(x,y,r,color){
  const g=ctx.createRadialGradient(x,y,0,x,y,r);g.addColorStop(0,color);g.addColorStop(1,'transparent');ctx.fillStyle=g;ctx.fillRect(x-r,y-r,r*2,r*2)
 }
 light(mid,H*.76,L*1.36,inside?'#31237760':'#a50a1338')
 if(burst>.01)light(mid,H*.57,L*2,'rgba(249,30,44,'+burst*.66+')')
 ctx.globalAlpha=1-zoom
 for(let side of [-1,1]){
  ctx.beginPath()
  for(let j=0;j<260;j++){
   const h=j/260,x=mid+side*L*(.17+h*.3)*Math.sin(h*5.8+.52*Math.sin(t*.7))
   ctx.lineTo(x,H*(.32+.8*h))
  }
  const grad=ctx.createLinearGradient(0,H*.3,0,H);['#33304100','#ee8578','#762434','#ffdfca','#a02c41'].forEach((c,i)=>grad.addColorStop(i/4,c))
  ctx.strokeStyle=grad;ctx.lineWidth=1.8;ctx.stroke()
 }
 ctx.globalCompositeOperation='source-over'
 if(zoom>.001&&bone.naturalWidth){
  const gap=L*.215,shift=pos*gap*1.25+Math.sin(t*.5)*9
  for(let j=-3;j<H/gap+4;j++){
   let y=j*gap-shift%gap,x=mid+Math.sin(y/H*5+t*.3)*L*.09
   let f=((y/gap+pos*1.25)*.43+t*.55+pos*2+1600)%16
   for(let q=0;q<2;q++){
    let s=(Math.floor(f)+q)%16
    ctx.globalAlpha=zoom*(q?f%1:1-(f%1)*.6)*.85
    ctx.drawImage(bone,s%4*360,Math.floor(s/4)*210,360,210,x-L*.51,y-L*.3,L*1.02,L*.6)
   }
  }
 }
 ctx.globalCompositeOperation='lighter'
 const palette=zoom>.6?['#657fff','#ff6688','#78ddff','#ef8aff']:['#fb2825','#f34c32','#ff8c27','#ffd199']
 for(const [a,b,c,d] of dust){
  const y=(a+t*(.012+.035*d))%1,h=1-y,phase=14*b+t*.32+y*6
  const scatter=(1-zoom)*(.1+h*h*1.15)*Math.max(W*.52,L)+zoom*L*(.25+.65*c)+burst*W
  const x=mid+Math.sin(phase)*scatter*d
  ctx.globalAlpha=(.06+.68*c*c*c)*(zoom||h**1.8)*(.58+.42*Math.sin(t*1.7+b*420))
  ctx.fillStyle=palette[Math.floor(d*4)]
  const r=(.5+2.7*c**6)*(1+burst*3)
  ctx.beginPath();ctx.arc(x,h*H,r,0,7);ctx.fill()
 }
 ctx.globalAlpha=1;ctx.globalCompositeOperation='source-over'
 if(!inside)return
 cards.forEach((card,i)=>{
  const u=(i-pos+52.5)%5-2.5,dist=Math.abs(u),active=dist<.5
  card.style.opacity=zoom*Math.max(0,1-dist*.56)
  card.style.zIndex=String(20-Math.round(10*dist))
  card.style.pointerEvents=dist>1.4?'none':'auto'
  card.tabIndex=i===index?0:-1
  card.style.transform='translate3d('+u*112+'%,'+(u*18+(paused?0:Math.sin(t+i)*2))+'%,'+(-dist*185-(1-zoom)*800)+'px) rotateY('+(-u*36-11+(paused?0:mx*16))+'deg) rotateX('+(paused?0:-my*11)+'deg) rotateZ('+(u*3+2)+'deg)'
 })
}
requestAnimationFrame(frame)
