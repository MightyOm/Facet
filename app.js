const $=id=>document.getElementById(id);
const out=$('out'),video=$('v'),cap=document.createElement('canvas'),cx=cap.getContext('2d',{willReadFrequently:true});
let T=[],filterId='grayscale',mode=3,sel=false,pend=[],shp=null,regions=[],uid=0,cvOK=false,camOK=false,rendered=false,stream=null,dl=null;

/* ---- helpers (all Mats go in T and are freed every frame) ---- */
const mk=()=>{const m=new cv.Mat();T.push(m);return m};
const K=(r,c,a,t)=>{const m=cv.matFromArray(r,c,t===undefined?cv.CV_32F:t,a);T.push(m);return m};
const gray=s=>{const g=mk();cv.cvtColor(s,g,cv.COLOR_RGBA2GRAY);return g};
const toRGBA=g=>{const d=mk();cv.cvtColor(g,d,cv.COLOR_GRAY2RGBA);return d};
const rgbOf=s=>{const d=mk();cv.cvtColor(s,d,cv.COLOR_RGBA2RGB);return d};
const rgbaOf=m=>{const d=mk();cv.cvtColor(m,d,cv.COLOR_RGB2RGBA);return d};
const lut=f=>K(1,256,Array.from({length:256},(_,i)=>f(i)),cv.CV_8U);
const conv=(s,k,delta)=>{const d=mk();cv.filter2D(s,d,-1,K(k.length===9?3:1,k.length===9?3:k.length,k),new cv.Point(-1,-1),delta||0,cv.BORDER_DEFAULT);return d};
const sepiaM=[.393,.769,.189,0,.349,.686,.168,0,.272,.534,.131,0,0,0,0,1];
/* ---- Comic glitch: cel-shaded comic art broken into tinted, rotated shards. Cuts are random per region (seeded), then static ---- */
const SC=new Map();let _cel=null,_sat=null;
const mkL=f=>cv.matFromArray(1,256,cv.CV_8U,Array.from({length:256},(_,i)=>Math.max(0,Math.min(255,Math.round(f(i))))));
function shift(m,dx,dy){
 const o=m.clone();T.push(o);dx=Math.round(dx);dy=Math.round(dy);
 const cw=m.cols-Math.abs(dx),ch=m.rows-Math.abs(dy);if(cw<=0||ch<=0)return o;
 const a=m.roi(new cv.Rect(Math.max(0,-dx),Math.max(0,-dy),cw,ch)),b=o.roi(new cv.Rect(Math.max(0,dx),Math.max(0,dy),cw,ch));
 T.push(a,b);a.copyTo(b);return o;
}
/* modern comic art: smooth flat colour, stepped cel shading, cool shadows / warm lights, clean black ink */
function comicArt(rgb){
 const w=rgb.cols,h=rgb.rows,small=mk(),bil=mk(),sm=mk(),hsv=mk(),col=mk(),g=mk();
 cv.resize(rgb,small,new cv.Size(Math.max(1,w>>1),Math.max(1,h>>1)),0,0,cv.INTER_AREA);
 cv.bilateralFilter(small,bil,7,45,7);cv.resize(bil,sm,new cv.Size(w,h),0,0,cv.INTER_LINEAR);
 _cel=_cel||mkL(i=>{const x=Math.pow(i/255,.58)*4,f=Math.floor(x),s=Math.min(1,Math.max(0,(x-f-.5)*6+.5));return 30+(f+s)/4*222});
 _sat=_sat||mkL(i=>i*1.3+6);
 cv.cvtColor(sm,hsv,cv.COLOR_RGB2HSV);const v=mk2();cv.split(hsv,v);
 const P=[0,1,2].map(i=>{const m=v.get(i);T.push(m);return m}),S=mk(),V=mk(),nv=mk2(),out=mk();
 cv.LUT(P[1],_sat,S);cv.LUT(P[2],_cel,V);nv.push_back(P[0]);nv.push_back(S);nv.push_back(V);cv.merge(nv,col);cv.cvtColor(col,out,cv.COLOR_HSV2RGB);
 /* split tone */
 cv.cvtColor(sm,g,cv.COLOR_RGB2GRAY);const g3=mk(),pos=mk(),neg=mk();cv.cvtColor(g,g3,cv.COLOR_GRAY2RGB);
 const lut3=f=>{const a=new Uint8Array(768);for(let i=0;i<256;i++){const t=i/255,sh=Math.max(0,1-t/.55),hi=Math.max(0,(t-.45)/.45),o=f(sh,Math.min(1,hi));for(let j=0;j<3;j++)a[i*3+j]=Math.max(0,o[j])}const m=new cv.Mat(1,256,cv.CV_8UC3);m.data.set(a);T.push(m);return m};
 cv.LUT(g3,lut3((s,h)=>[20*h,6*s+6*h,24*s]),pos);cv.LUT(g3,lut3((s,h)=>[12*s,0,16*h]),neg);cv.add(out,pos,out);cv.subtract(out,neg,out);
 /* ink: difference of Gaussians for detail lines, Canny for bold contours */
 const a=mk(),b=mk(),dg=mk(),ink=mk(),ed=mk(),ker=cv.Mat.ones(2,2,cv.CV_8U);T.push(ker);
 cv.GaussianBlur(g,a,new cv.Size(3,3),.8);cv.GaussianBlur(g,b,new cv.Size(9,9),2);cv.subtract(b,a,dg);
 cv.threshold(dg,ink,4,255,cv.THRESH_BINARY);cv.medianBlur(ink,ink,3);
 cv.Canny(a,ed,40,100);cv.dilate(ed,ed,ker);cv.bitwise_or(ink,ed,ink);
 const inv=mk(),inv3=mk();cv.GaussianBlur(ink,ink,new cv.Size(3,3),0);cv.bitwise_not(ink,inv);cv.cvtColor(inv,inv3,cv.COLOR_GRAY2RGB);
 cv.multiply(out,inv3,out,1/255);
 return out;
}
const TINTS=[[40,205,60],[235,45,165],[20,175,170],[215,40,45],[60,90,215],[140,70,200],[240,135,30],[25,150,185]];
function shardCache(w,h,seed){
 const key=w+'x'+h+':'+seed;let g=SC.get(key);if(g)return g;
 if(SC.size>=16){const k=SC.keys().next().value;SC.get(k).cells.forEach(c=>c.mask.delete());SC.delete(k)}
 let sd=seed>>>0;const rnd=()=>{sd=(sd+0x6D2B79F5)>>>0;let t=sd;t=Math.imul(t^t>>>15,t|1);t^=t+Math.imul(t^t>>>7,t|61);return((t^t>>>14)>>>0)/4294967296};
 /* random straight cuts, spaced around the middle so the face stays mostly whole */
 const n=Math.min(w,h)<220?5:7,turn=rnd()*6.283,L=[];
 for(let i=0;i<n;i++){const a=turn+(i+(rnd()-.5)*.7)*6.283/n,r=.2+rnd()*.16,px=w*(.5+Math.cos(a)*r),py=h*(.45+Math.sin(a)*r*1.15),d=a+1.5708+(rnd()-.5)*1.1;
  L.push([px,py,Math.cos(d),Math.sin(d)])}
 const codeAt=(x,y)=>{let c=0;for(let i=0;i<n;i++){const l=L[i];if(l[2]*(y-l[1])-l[3]*(x-l[0])>0)c|=1<<i}return c};
 const code=new Uint8Array(w*h),box=Array.from({length:1<<n},()=>({area:0,x0:w,y0:h,x1:0,y1:0}));
 for(let y=0,i=0;y<h;y++)for(let x=0;x<w;x++,i++){const c=codeAt(x,y),q=box[c];code[i]=c;q.area++;if(x<q.x0)q.x0=x;if(x>q.x1)q.x1=x;if(y<q.y0)q.y0=y;if(y>q.y1)q.y1=y}
 const mid=codeAt(w*.5,h*.45);
 const picks=box.map((q,id)=>({q,id})).filter(o=>o.id!==mid&&o.q.area>w*h*.012).sort((a,b)=>b.q.area-a.q.area).slice(0,8);
 const tints=TINTS.map(c=>[rnd(),c]).sort((a,b)=>a[0]-b[0]).map(x=>x[1]);
 /* a different spot of the feed for every coloured shard: a 3x3 grid of spots in random order */
 const spots=[0,1,2,3,4,5,6,7,8].map(k=>[rnd(),[.2+(k%3)*.3+(rnd()-.5)*.1,.2+((k/3)|0)*.3+(rnd()-.5)*.1]]).sort((a,b)=>a[0]-b[0]).map(x=>x[1]);
 const cells=picks.map(({q,id},i)=>{
  const rw=q.x1-q.x0+1,rh=q.y1-q.y0+1,d=new Uint8Array(rw*rh);
  for(let y=0;y<rh;y++)for(let x=0;x<rw;x++)d[y*rw+x]=code[(y+q.y0)*w+x+q.x0]===id?255:0;
  const mask=new cv.Mat(rh,rw,cv.CV_8UC1);mask.data.set(d);
  /* most shards hold an enlarged copy turned to any angle: [scale, source x, source y, degrees] */
  const[sx,sy]=spots[i],z=i<5?[1.2+rnd()*.35,sx,sy,rnd()*360]:[1,sx,sy,0];
  return {s:{c:tints[i%tints.length],z},mask,x:q.x0,y:q.y0,w:rw,h:rh};
 });
 g={cells};SC.set(key,g);return g;
}
/* large regions are processed at 800px and scaled back, to keep the live preview responsive */
function comic(s,p){
 const k=800/Math.max(s.cols,s.rows);if(k>=1)return comicCore(s,p);
 const sm=mk(),up=mk();cv.resize(s,sm,new cv.Size(Math.round(s.cols*k),Math.max(1,Math.round(s.rows*k))),0,0,cv.INTER_AREA);
 cv.resize(comicCore(sm,p),up,new cv.Size(s.cols,s.rows),0,0,cv.INTER_CUBIC);return up;
}
function comicCore(s,p){
 const w=s.cols,h=s.rows;
 if(w<24||h<24){const c=s.clone();T.push(c);return c}
 const g=shardCache(w,h,p&&p.seed!==undefined?p.seed:7),rgb=rgbOf(s),art=mk();cv.addWeighted(comicArt(rgb),.55,rgb,.45,0,art);const out=art.clone();T.push(out);
 for(const c of g.cells){
  const dst=out.roi(new cv.Rect(c.x,c.y,c.w,c.h));T.push(dst);let src;
  if(c.s.z){const[z,sx,sy,deg]=c.s.z,r=deg*Math.PI/180,p=z*Math.cos(r),q=z*Math.sin(r),M=K(2,3,[p,q,c.w/2-p*sx*w-q*sy*h,-q,p,c.h/2+q*sx*w-p*sy*h]);src=mk();
   cv.warpAffine(art,src,M,new cv.Size(c.w,c.h),cv.INTER_LINEAR,cv.BORDER_REFLECT,new cv.Scalar())}
  else{src=art.roi(new cv.Rect(c.x,c.y,c.w,c.h));T.push(src)}
  const gr=mk(),g3=mk(),tint=mk(),mix=mk();cv.cvtColor(src,gr,cv.COLOR_RGB2GRAY);cv.cvtColor(gr,g3,cv.COLOR_GRAY2RGB);
  const a=new Uint8Array(768),C=c.s.c;for(let i=0;i<256;i++){const t=i/255;for(let j=0;j<3;j++)a[i*3+j]=Math.round(t<.55?C[j]*t/.55:C[j]+(255-C[j])*(t-.55)/.45)}
  const lt=new cv.Mat(1,256,cv.CV_8UC3);lt.data.set(a);T.push(lt);cv.LUT(g3,lt,tint);cv.addWeighted(tint,.72,src,.28,0,mix);
  mix.copyTo(dst,c.mask);
 }
 /* a light red/blue misregistration, the cuts themselves are not drawn */
 const d=Math.max(1,Math.round(Math.min(w,h)*.006)),v=mk2();cv.split(out,v);
 const P=[0,1,2].map(i=>{const m=v.get(i);T.push(m);return m}),nv=mk2(),fin=mk();
 nv.push_back(shift(P[0],-d,0));nv.push_back(P[1]);nv.push_back(shift(P[2],d,0));cv.merge(nv,fin);
 return rgbaOf(fin);
}
/* ---- RGB custom tone: keeps luminance, replaces chroma with the tint, fades at pure black/white ---- */
const TONE={rgb:[128,0,255],k:.5,h:270,s:1,v:1};
function toneLut(c){
 const Y=.299*c[0]+.587*c[1]+.114*c[2],a=new Uint8Array(768);
 for(let i=0;i<256;i++){const g=i/255,w=4*g*(1-g)*1.2;for(let j=0;j<3;j++)a[i*3+j]=Math.max(0,Math.min(255,Math.round(i+(c[j]-Y)*w)))}
 const t=new cv.Mat(1,256,cv.CV_8UC3);t.data.set(a);T.push(t);return t;
}
function tone(s,p){
 p=p||TONE;const o=rgbOf(s);if(!(p.k>0))return rgbaOf(o);
 const g=gray(s),g3=mk(),t=mk(),d=mk();
 cv.cvtColor(g,g3,cv.COLOR_GRAY2RGB);cv.LUT(g3,toneLut(p.rgb),t);cv.addWeighted(o,1-p.k,t,p.k,0,d);
 return rgbaOf(d);
}
const FILTERS=[
['grayscale','Grayscale',s=>toRGBA(gray(s))],
['sepia','Sepia tone',s=>{const d=mk();cv.transform(s,d,K(4,4,sepiaM));return d}],
['gauss','Gaussian blur',s=>{const d=mk();cv.GaussianBlur(s,d,new cv.Size(31,31),0);return d}],
['canny','Canny edges',s=>{const e=mk();cv.Canny(gray(s),e,80,160);return toRGBA(e)}],
['invert','Negative',s=>{const d=mk();cv.bitwise_not(rgbOf(s),d);return rgbaOf(d)}],
['thresh','Threshold',s=>{const d=mk();cv.threshold(gray(s),d,0,255,cv.THRESH_BINARY|cv.THRESH_OTSU);return toRGBA(d)}],
['pixel','Pixelation',s=>{const sm=mk(),d=mk();cv.resize(s,sm,new cv.Size(Math.max(1,s.cols/14|0),Math.max(1,s.rows/14|0)),0,0,cv.INTER_AREA);cv.resize(sm,d,new cv.Size(s.cols,s.rows),0,0,cv.INTER_NEAREST);return d}],
['sharp','Sharpen',s=>conv(s,[0,-1,0,-1,5,-1,0,-1,0])],
['emboss','Emboss',s=>toRGBA(conv(gray(s),[-2,-1,0,-1,1,1,0,1,2],128))],
['cartoon','Cartoon',s=>{const b=mk(),q=mk(),m=mk(),e=mk(),e3=mk(),c=mk();cv.bilateralFilter(rgbOf(s),b,5,60,60);cv.LUT(b,lut(i=>(i>>5)*36),q);cv.medianBlur(gray(s),m,5);cv.adaptiveThreshold(m,e,255,cv.ADAPTIVE_THRESH_MEAN_C,cv.THRESH_BINARY,9,7);cv.cvtColor(e,e3,cv.COLOR_GRAY2RGB);cv.bitwise_and(q,e3,c);return rgbaOf(c)}],
['sobel','Sobel edges',s=>{const g=gray(s),gx=mk(),gy=mk(),ax=mk(),ay=mk(),d=mk();cv.Sobel(g,gx,cv.CV_16S,1,0,3);cv.Sobel(g,gy,cv.CV_16S,0,1,3);cv.convertScaleAbs(gx,ax,2,0);cv.convertScaleAbs(gy,ay,2,0);cv.addWeighted(ax,.5,ay,.5,0,d);return toRGBA(d)}],
['vintage','Vintage',s=>{const t=mk(),d=mk();cv.transform(s,t,K(4,4,[.6358,.4614,.1134,0,.2094,.8116,.1008,0,.1632,.3204,.4786,0,0,0,0,1]));t.convertTo(d,-1,.85,22);return d}],
['bc','Brightness and contrast',s=>{const d=mk();s.convertTo(d,-1,1.3,20);return d}],
['rgb','RGB separation',s=>{const v=mk2(),nv=mk2(),d=mk(),dx=Math.max(4,s.cols*.02|0);cv.split(s,v);const sh=(m,x)=>{const o=mk();cv.warpAffine(m,o,K(2,3,[1,0,x,0,1,0]),new cv.Size(m.cols,m.rows),cv.INTER_NEAREST,cv.BORDER_REPLICATE,new cv.Scalar());return o};const p=[0,1,2,3].map(i=>{const m=v.get(i);T.push(m);return m});nv.push_back(sh(p[0],-dx));nv.push_back(p[1]);nv.push_back(sh(p[2],dx));nv.push_back(p[3]);cv.merge(nv,d);return d}],
['poster','Posterize',s=>{const d=mk();cv.LUT(s,lut(i=>(i>>6)*85),d);return d}],
['motion','Motion blur',s=>conv(s,Array(31).fill(1/31))],
['comic','Comic glitch',comic],
['tone','RGB custom tone',tone]
];
function mk2(){const v=new cv.MatVector();T.push(v);return v}
const fName=id=>FILTERS.find(f=>f[0]===id)[1];

/* ---- regions ---- */
function buildMask(rg,w,h){
 if(rg.mask)rg.mask.delete();
 if(rg.mode==='oval'){
  const cx=Math.round(rg.c.x*(w-1)),cy=Math.round(rg.c.y*(h-1)),rx=Math.max(1,Math.round(rg.rx*(w-1))),ry=Math.max(1,Math.round(rg.ry*(h-1)));
  const em=cv.Mat.zeros(h,w,cv.CV_8UC1);
  cv.ellipse(em,new cv.Point(cx,cy),new cv.Size(rx,ry),0,0,360,new cv.Scalar(255),-1,cv.LINE_8,0);
  const x0=Math.max(0,cx-rx),y0=Math.max(0,cy-ry),x1=Math.min(w-1,cx+rx),y1=Math.min(h-1,cy+ry);
  rg.rect={x:x0,y:y0,width:x1-x0+1,height:y1-y0+1};rg.mask=em;rg.mw=w;rg.mh=h;
  return;
 }
 const px=rg.pts.map(p=>[Math.round(p.x*(w-1)),Math.round(p.y*(h-1))]).flat();
 const pm=cv.matFromArray(rg.pts.length,1,cv.CV_32SC2,px),mv=new cv.MatVector();
 mv.push_back(pm);
 const m=cv.Mat.zeros(h,w,cv.CV_8UC1);
 cv.fillPoly(m,mv,new cv.Scalar(255));
 rg.rect=cv.boundingRect(pm);rg.mask=m;rg.mw=w;rg.mh=h;
 pm.delete();mv.delete();
}
function drop(rg){if(rg.mask)rg.mask.delete()}

/* ---- render loop ---- */
function render(w,h){
 const src=cv.imread(cap);T.push(src);
 const work=src.clone();T.push(work);
 for(const rg of regions){
  if(rg.mw!==w||rg.mh!==h)buildMask(rg,w,h);
  const r=rg.rect,rc=new cv.Rect(r.x,r.y,r.width,r.height);
  const sr=src.roi(rc);T.push(sr);
  let o;try{o=FILTERS.find(f=>f[0]===rg.filter)[2](sr,rg.params)}catch(e){console.error(e);continue}
  const mr=rg.mask.roi(rc),dr=work.roi(rc);T.push(mr,dr);
  o.copyTo(dr,mr);               /* composite only inside the polygon mask */
 }
 const rgb=mk();cv.cvtColor(work,rgb,cv.COLOR_RGBA2RGB);cv.cvtColor(rgb,work,cv.COLOR_RGB2RGBA);
 cv.imshow(out,work);
 if(!rendered){rendered=true;$('msg').hidden=true}
}
function loop(){
 requestAnimationFrame(loop);
 if(!cvOK||!camOK||video.readyState<2||!video.videoWidth)return;
 const w=video.videoWidth,h=video.videoHeight;
 if(cap.width!==w||cap.height!==h){cap.width=w;cap.height=h}
 cx.drawImage(video,0,0,w,h);
 try{render(w,h)}catch(e){console.error(e)}
 for(const m of T){try{m.delete()}catch(e){}}
 T=[];
}

/* ---- live filter previews (two tiles refreshed every other frame) ---- */
const tc=document.createElement('canvas'),tx=tc.getContext('2d',{willReadFrequently:true});
let ti=0,fc=0;
function pattern(x,w,h){const g=x.createLinearGradient(0,0,w,h);g.addColorStop(0,'#e8a33d');g.addColorStop(.5,'#3d8be8');g.addColorStop(1,'#c23d7a');x.fillStyle=g;x.fillRect(0,0,w,h);x.fillStyle='#f2f2f2';x.beginPath();x.arc(w*.35,h*.45,h*.28,0,7);x.fill();x.fillStyle='#222';x.fillRect(w*.6,h*.2,w*.25,h*.6)}
function thumbs(w,h){
 const tw=96,th=w?Math.max(1,Math.round(96*h/w)):72;
 if(tc.width!==tw||tc.height!==th){tc.width=tw;tc.height=th}
 if(w)tx.drawImage(video,0,0,tw,th);else pattern(tx,tw,th);
 const s=cv.imread(tc);T.push(s);
 for(let n=0;n<2;n++){
  const f=FILTERS[ti++%FILTERS.length],cvs=document.querySelector('canvas[data-c="'+f[0]+'"]');
  try{const o=f[2](s),rgb=mk();cv.cvtColor(o,rgb,cv.COLOR_RGBA2RGB);cv.imshow(cvs,rgb)}catch(e){console.error(e)}
 }
}

/* ---- filter previews: each filter run once on a sample photo ---- */
const SAMPLE='data:image/jpeg;base64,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';
function sampleThumbs(only){
 const im=new Image();
 im.onload=()=>{
  tc.width=192;tc.height=192;tx.drawImage(im,0,0,192,192);
  const s=cv.imread(tc);T.push(s);
  for(const f of FILTERS){if(only&&f[0]!==only)continue;
   const cvs=document.querySelector('canvas[data-c="'+f[0]+'"]');
   try{const o=f[2](s),rgb=mk();cv.cvtColor(o,rgb,cv.COLOR_RGBA2RGB);cv.imshow(cvs,rgb)}catch(e){console.error(e)}
  }
  for(const m of T){try{m.delete()}catch(e){}}T=[];
 };
 im.src=SAMPLE;
}

/* ---- coordinates: displayed point -> normalized frame position ---- */
function frameRect(){
 const r=out.getBoundingClientRect(),s=Math.min(r.width/out.width,r.height/out.height),dw=out.width*s,dh=out.height*s;
 return {r,dw,dh,ox:(r.width-dw)/2,oy:(r.height-dh)/2};
}
function toNorm(e,clamp){
 const f=frameRect(),x=(e.clientX-f.r.left-f.ox)/f.dw,y=(e.clientY-f.r.top-f.oy)/f.dh;
 if(clamp)return {x:Math.min(1,Math.max(0,x)),y:Math.min(1,Math.max(0,y))};
 return x<0||x>1||y<0||y>1?null:{x,y};
}
out.addEventListener('pointerdown',e=>{
 if(!sel||!rendered||e.button>0)return;
 e.preventDefault();
 const p=toNorm(e);if(!p)return;
 if(mode==='oval'||mode==='free'){
  try{out.setPointerCapture(e.pointerId)}catch(_){}
  shp=mode==='oval'?{kind:'oval',c:p,rx:0,ry:0,drag:true}:{kind:'free',pts:[p],drag:true};
  ui();return;
 }
 pend.push(p);
 if(pend.length===mode){regions.push({id:++uid,filter:filterId,params:snap(),mode,pts:pend,mask:null,rect:null,mw:0,mh:0});pend=[]}
 ui();
});

/* ---- oval / freehand: drag with left button, right-click release applies ---- */
const ov=$('ov'),oc=ov.getContext('2d'),SHAPE={3:'Triangle',4:'Quad',oval:'Oval',free:'Freehand'};
out.addEventListener('contextmenu',e=>e.preventDefault());
out.addEventListener('pointermove',e=>{
 if(!shp||!shp.drag)return;
 const p=toNorm(e,true);
 if(shp.kind==='oval'){shp.rx=Math.abs(p.x-shp.c.x);shp.ry=Math.abs(p.y-shp.c.y)}
 else{const q=shp.pts[shp.pts.length-1];if(Math.hypot((p.x-q.x)*out.width,(p.y-q.y)*out.height)>2)shp.pts.push(p)}
 drawOv();
});
out.addEventListener('pointerup',e=>{
 if(!shp)return;
 if(e.button===0&&shp.drag){shp.drag=false;if(e.pointerType==='touch')finishShape();else drawOv()}
 else if(e.button===2&&!shp.drag){e.preventDefault();finishShape()}
});
out.addEventListener('pointercancel',()=>{if(shp&&shp.drag){shp.drag=false;drawOv()}});
function finishShape(){
 const s=shp;shp=null;
 if(s&&s.kind==='oval'&&s.rx*out.width>=2&&s.ry*out.height>=2)regions.push({id:++uid,filter:filterId,params:snap(),mode:'oval',c:s.c,rx:s.rx,ry:s.ry,mask:null,rect:null,mw:0,mh:0});
 else if(s&&s.kind==='free'&&s.pts.length>=3)regions.push({id:++uid,filter:filterId,params:snap(),mode:'free',pts:s.pts,mask:null,rect:null,mw:0,mh:0});
 ui();
}
/* temporary dashed overlay: a separate canvas above the preview, never part of the frame or the PNG */
function drawOv(){
 const r=out.getBoundingClientRect(),d=window.devicePixelRatio||1,W=Math.round(r.width*d),H=Math.round(r.height*d);
 if(ov.width!==W||ov.height!==H){ov.width=W;ov.height=H}
 oc.setTransform(d,0,0,d,0,0);oc.clearRect(0,0,r.width,r.height);
 if(!sel||!rendered)return;
 const f=frameRect(),X=p=>f.ox+p.x*f.dw,Y=p=>f.oy+p.y*f.dh,poly=pts=>()=>pts.forEach((p,i)=>i?oc.lineTo(X(p),Y(p)):oc.moveTo(X(p),Y(p)));
 let path=null;
 if((mode===3||mode===4)&&pend.length)path=poly(pend);
 else if(shp&&shp.kind==='oval')path=()=>oc.ellipse(X(shp.c),Y(shp.c),Math.max(.1,shp.rx*f.dw),Math.max(.1,shp.ry*f.dh),0,0,Math.PI*2);
 else if(shp&&shp.kind==='free')path=poly(shp.pts);
 if(!path)return;
 [['rgba(0,0,0,.8)',2.5,0],['#fff',1.5,6]].forEach(([c,wd,off])=>{oc.beginPath();path();oc.setLineDash([6,6]);oc.lineDashOffset=off;oc.strokeStyle=c;oc.lineWidth=wd;oc.stroke()});
 if(mode===3||mode===4){oc.setLineDash([]);oc.fillStyle='#fff';oc.strokeStyle='#000';oc.lineWidth=1;pend.forEach(p=>{oc.fillRect(X(p)-2.5,Y(p)-2.5,5,5);oc.strokeRect(X(p)-2.5,Y(p)-2.5,5,5)})}
}
if(window.ResizeObserver)new ResizeObserver(drawOv).observe(out);
window.addEventListener('resize',drawOv);

/* ---- UI state ---- */
function setSel(on){sel=on;pend=[];shp=null;ui()}
function setMode(m){mode=m;pend=[];shp=null;ui()}
function ui(){
 $('selbtn').classList.toggle('on',sel);
 $('selbtn').textContent=sel?'Selecting (click to stop)':'Select region';
 $('selbtn').setAttribute('aria-pressed',sel);
 out.classList.toggle('sel',sel);
 $('m3').classList.toggle('on',mode===3);$('m4').classList.toggle('on',mode===4);$('mo').classList.toggle('on',mode==='oval');$('mf').classList.toggle('on',mode==='free');
 document.querySelectorAll('#filters button').forEach(b=>b.classList.toggle('on',b.dataset.id===filterId));
 $('sF').textContent='Filter: '+fName(filterId);
 $('sM').textContent='Shape: '+({3:'triangle',4:'quadrilateral',oval:'oval',free:'freehand'})[mode];
 $('sS').textContent=sel?'Select on: '+((mode===3||mode===4)?'point '+(pend.length+1)+' of '+mode:(shp&&!shp.drag?'right-click to apply':mode==='oval'?'drag from centre':'hold and draw')):'Select off';
 $('sN').textContent=regions.length+(regions.length===1?' region':' regions');
 $('none').hidden=regions.length>0;$('clear').hidden=!regions.length;
 $('regions').innerHTML=regions.map(r=>'<li><span>'+fName(r.filter)+(r.params&&r.params.rgb?' <i class="sw" style="background:rgb('+r.params.rgb+')"></i>':'')+'</span><small>'+SHAPE[r.mode]+'</small><button data-rm="'+r.id+'" aria-label="Remove region">&times;</button></li>').join('');
 $('tone').hidden=filterId!=='tone';
 drawOv();
}
$('regions').addEventListener('click',e=>{
 const id=+e.target.dataset.rm;if(!id)return;
 regions=regions.filter(r=>{if(r.id===id)drop(r);return r.id!==id});ui();
});
$('filters').innerHTML=FILTERS.map(f=>'<button data-id="'+f[0]+'"><canvas data-c="'+f[0]+'" width="64" height="64"></canvas><span>'+f[1]+'</span></button>').join('');
$('filters').addEventListener('click',e=>{const b=e.target.closest('button'),id=b&&b.dataset.id;if(id){filterId=id;pend=[];shp=null;ui()}});
$('m3').onclick=()=>setMode(3);
$('m4').onclick=()=>setMode(4);
$('mo').onclick=()=>setMode('oval');
$('mf').onclick=()=>setMode('free');
$('selbtn').onclick=()=>setSel(!sel);
function askReset(){if(regions.length)$('cf').hidden=false}
function resetAll(){regions.forEach(drop);regions=[];pend=[];shp=null;$('cf').hidden=true;ui()}
$('clear').onclick=askReset;$('cfy').onclick=resetAll;$('cfn').onclick=()=>$('cf').hidden=true;

function fs(){
 const on=!document.body.classList.toggle('fs')===false;
 if(on)document.documentElement.requestFullscreen?.().catch(()=>{});
 else if(document.fullscreenElement)document.exitFullscreen();
}
document.addEventListener('fullscreenchange',()=>{if(!document.fullscreenElement)document.body.classList.remove('fs')});

/* ---- capture ---- */
function flash(t){$('sN').textContent=t;setTimeout(ui,3500)}
function capture(){
 if(!rendered)return;
 const p=n=>String(n).padStart(2,'0'),d=new Date();
 const name='facet-capture-'+d.getFullYear()+'-'+p(d.getMonth()+1)+'-'+p(d.getDate())+'-'+p(d.getHours())+'-'+p(d.getMinutes())+'-'+p(d.getSeconds())+'.png';
 const bin=atob(out.toDataURL('image/png').split(',')[1]),u=new Uint8Array(bin.length);
 for(let i=0;i<bin.length;i++)u[i]=bin.charCodeAt(i);
 const blob=new Blob([u],{type:'image/png'});
 if(dl){dl.save({filename:name,data:blob}).then(()=>flash('Saved '+name)).catch(e=>flash(e&&e.code==='declined'?'Save cancelled':'Save failed'))}
 else{const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download=name;document.body.appendChild(a);a.click();a.remove();flash('Saved '+name)}
}
$('capbtn').onclick=capture;

document.addEventListener('keydown',e=>{
 const t=e.target;
 if(e.ctrlKey||e.metaKey||e.altKey||(/^(TEXTAREA|SELECT)$/.test(t.tagName)||(t.tagName==='INPUT'&&!/^(range|checkbox|radio|button)$/.test(t.type)))||t.isContentEditable)return;
 const k=e.key.toLowerCase();
 if(k==='v'&&!e.repeat)setSel(!sel);
 else if(k==='c'&&!e.repeat)capture();
 else if(k==='escape'){if(pend.length||shp){pend=[];shp=null;ui()}else if(!$('cf').hidden)$('cf').hidden=true}
 else if(k==='f'&&!e.repeat)fs();
 else if(k==='r'&&!e.repeat)askReset();
});

/* ---- camera ---- */
function camStatus(t,on){$('cam').textContent=t;$('dot').classList.toggle('on',!!on)}
async function startCam(id){
 try{
  if(stream)stream.getTracks().forEach(t=>t.stop());
  camOK=false;camStatus('Starting camera');
  stream=await navigator.mediaDevices.getUserMedia({audio:false,video:Object.assign({width:{ideal:1280},height:{ideal:720}},id?{deviceId:{exact:id}}:{})});
  video.srcObject=stream;await video.play();camOK=true;
  const s=stream.getVideoTracks()[0].getSettings();
  camStatus('Camera live '+s.width+'\u00d7'+s.height,true);
  const ds=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind==='videoinput');
  const sl=$('dev');sl.innerHTML=ds.map((d,i)=>'<option value="'+d.deviceId+'">'+(d.label||'Camera '+(i+1)).replace(/</g,'&lt;')+'</option>').join('');
  sl.value=s.deviceId||'';sl.hidden=ds.length<2;
 }catch(err){
  camStatus('Camera unavailable');
  $('msg').hidden=false;
  $('msg').textContent='Camera access was blocked or no camera was found ('+(err&&err.name||'error')+'). Allow camera access for this page, or open it in its own browser tab.';
 }
}
$('dev').onchange=e=>startCam(e.target.value);

/* ---- OpenCV.js ---- */
function cvReady(){return new Promise(res=>{
 const c=window.cv;let done=false;const fin=()=>{if(!done){done=true;res()}};
 if(!c||c.Mat)return fin();
 c.onRuntimeInitialized=fin;
 if(typeof c.then==='function')c.then(m=>{if(m&&m.Mat)window.cv=m;fin()});
})}
const sc=document.createElement('script');
sc.src='https://cdn.jsdelivr.net/npm/@techstark/opencv-js@4.9.0-release.3/dist/opencv.js';
sc.onload=()=>cvReady().then(()=>{cvOK=!!(window.cv&&cv.Mat);if(!cvOK){$('msg').textContent='OpenCV failed to initialise.'}else sampleThumbs();});
sc.onerror=()=>{$('msg').textContent='OpenCV.js could not be loaded.'};
document.head.appendChild(sc);

if(window.claude&&claude.use)claude.use('downloads').then(d=>{dl=d}).catch(()=>{});

/* ---- RGB custom tone controls (global settings; every new region stores a snapshot, old regions never change) ---- */
const snap=()=>filterId==='tone'?{rgb:TONE.rgb.slice(),k:TONE.k}:filterId==='comic'?{seed:(Math.random()*4294967296)>>>0}:null;
function hsv2rgb(h,s,v){const f=n=>{const k=(n+h/60)%6;return v-v*s*Math.max(0,Math.min(k,4-k,1))};return[f(5),f(3),f(1)].map(x=>Math.round(x*255))}
function rgb2hsv(r,g,b,h0){r/=255;g/=255;b/=255;const mx=Math.max(r,g,b),d=mx-Math.min(r,g,b);let h=h0;
 if(d>0){h=mx===r?((g-b)/d+6)%6:mx===g?(b-r)/d+2:(r-g)/d+4;h*=60}return[h,mx?d/mx:0,mx]}
let tt=0;
function toneSet(o,from){
 if(o.hsv){[TONE.h,TONE.s,TONE.v]=o.hsv;TONE.rgb=hsv2rgb(TONE.h,TONE.s,TONE.v)}
 if(o.rgb){TONE.rgb=o.rgb;[TONE.h,TONE.s,TONE.v]=rgb2hsv(o.rgb[0],o.rgb[1],o.rgb[2],TONE.h)}
 if(o.k!==undefined)TONE.k=o.k;
 toneUI(from);clearTimeout(tt);tt=setTimeout(()=>{if(cvOK)sampleThumbs('tone')},120);
}
function toneUI(skip){
 const[r,g,b]=TONE.rgb,pct=Math.round(TONE.k*100);
 $('swatch').style.background='rgb('+r+','+g+','+b+')';
 if(skip!=='hex')$('hex').value='#'+TONE.rgb.map(x=>x.toString(16).padStart(2,'0')).join('').toUpperCase();
 if(skip!=='rgb')$('rgbv').value='rgb('+r+', '+g+', '+b+')';
 if(skip!=='hue')$('hue').value=Math.round(TONE.h);
 if(skip!=='int')$('int').value=pct;
 if(skip!=='intn')$('intn').value=pct;
 const c=$('sv'),x=c.getContext('2d'),W=c.width,H=c.height;
 x.fillStyle='hsl('+TONE.h+',100%,50%)';x.fillRect(0,0,W,H);
 let gr=x.createLinearGradient(0,0,W,0);gr.addColorStop(0,'#fff');gr.addColorStop(1,'rgba(255,255,255,0)');x.fillStyle=gr;x.fillRect(0,0,W,H);
 gr=x.createLinearGradient(0,0,0,H);gr.addColorStop(0,'rgba(0,0,0,0)');gr.addColorStop(1,'#000');x.fillStyle=gr;x.fillRect(0,0,W,H);
 const px=TONE.s*W,py=(1-TONE.v)*H;x.lineWidth=2;x.strokeStyle='#fff';x.beginPath();x.arc(px,py,6,0,7);x.stroke();x.lineWidth=1;x.strokeStyle='#000';x.beginPath();x.arc(px,py,7.5,0,7);x.stroke();
}
let svDrag=false;
const svPick=e=>{const r=$('sv').getBoundingClientRect(),cl=x=>Math.min(1,Math.max(0,x));toneSet({hsv:[TONE.h,cl((e.clientX-r.left)/r.width),1-cl((e.clientY-r.top)/r.height)]})};
$('sv').addEventListener('pointerdown',e=>{try{e.target.setPointerCapture(e.pointerId)}catch(_){}svDrag=true;e.preventDefault();svPick(e)});
$('sv').addEventListener('pointermove',e=>{if(svDrag)svPick(e)});
['pointerup','pointercancel'].forEach(t=>$('sv').addEventListener(t,()=>svDrag=false));
$('hue').addEventListener('input',e=>toneSet({hsv:[+e.target.value,TONE.s,TONE.v]},'hue'));
$('int').addEventListener('input',e=>toneSet({k:+e.target.value/100},'int'));
function field(id,parse,apply){
 const el=$(id);
 el.addEventListener('input',()=>{const v=parse(el.value);el.classList.toggle('bad',v===null);if(v!==null)apply(v,id)});
 el.addEventListener('change',()=>{el.classList.remove('bad');toneUI()});
}
field('rgbv',t=>{const m=/^\s*(?:rgb\s*\()?\s*(\d{1,3})\s*[, ]\s*(\d{1,3})\s*[, ]\s*(\d{1,3})\s*\)?\s*$/i.exec(t);if(!m)return null;const c=[+m[1],+m[2],+m[3]];return c.some(x=>x>255)?null:c},(v,id)=>toneSet({rgb:v},id));
field('hex',t=>{const m=/^\s*#?([0-9a-f]{6}|[0-9a-f]{3})\s*$/i.exec(t);if(!m)return null;let x=m[1];if(x.length===3)x=x.replace(/./g,'$&$&');return[0,2,4].map(i=>parseInt(x.substr(i,2),16))},(v,id)=>toneSet({rgb:v},id));
$('intn').addEventListener('change',e=>{const n=parseInt(e.target.value,10);toneSet({k:isNaN(n)?TONE.k:Math.min(100,Math.max(0,n))/100})});
field('intn',t=>{if(!/^\d{1,3}$/.test(t.trim()))return null;const n=+t;return n>100?null:n},(v,id)=>toneSet({k:v/100},id));
toneUI();ui();startCam();loop();
