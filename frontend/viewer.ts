import {color,type ColorOptions,colorTicks,fraction,valueAt,formatValue,threshold} from './color';
import {hoverTarget,type PlotTarget} from './plot-geometry';
import {drawAxes} from './axes';
import {Tooltip,AxisQueries} from './tooltip';
export type Statistics={method:string,min:number|null,max:number|null,mean:number|null,variance:number|null,count:number,total:number,masked_count:number,nonfinite_count:number,color_min:number,color_max:number,absmax:number,linthresh:number,histograms:Record<string,{edges:number[],counts:number[]}>};
export type TensorMeta={id:string,name:string,shape:number[],dtype:string,axes:string[],scope:string,kind:string,causal:boolean,stats:{min:number,max:number,method:string}|null,origin:string,inputs?:Record<string,string>|null};
type Tile={row:number,col:number,step:number,rows:number,cols:number,values:Float32Array,bitmap:ImageBitmap|null,style:string,painting:boolean};
type Scalar={row:number,col:number,value:string,dtype:string,masked:boolean,bits:string,origin:string};
export class Viewer {
 rangePending=false;distribution:Statistics|null=null;
 private tooltip=new Tooltip();private axisQueries=new AxisQueries();private hoverKey='';private hoverPoint={x:0,y:0};
 private axisFocus:PlotTarget|null=null;
 private ctx:CanvasRenderingContext2D;private worker:Worker;private jobs=new Map<number,(bitmap:ImageBitmap)=>void>();private job=0;
 private tiles=new Map<string,Tile>();private pending=new Map<string,AbortController>();private wanted=new Set<string>();
 private frame=0;private generation=0;private hoverTimer=0;private sequence=0;private dragging=false;private start:{x:number,y:number,ox:number,oy:number}|null=null;
 snapshot='synthetic-v1';meta:TensorMeta|null=null;transpose=false;reducer='mean'; options:ColorOptions={min:0,max:1,scale:'linear',palette:'indigo',causal:false,transpose:false};
 ox=0;oy=0;unit=1;private fitUnit=1;private selected:{row:number,col:number}|null=null;
 constructor(readonly canvas:HTMLCanvasElement,readonly mini:HTMLCanvasElement,readonly bar:HTMLCanvasElement,
  readonly onInspect:(s:Scalar)=>void,readonly onView:(s:{step:number,row:number,col:number,rows:number,cols:number,zoom:number,busy:boolean})=>void,
  readonly onError:(s:string)=>void){
  this.ctx=canvas.getContext('2d')!;
  this.worker=new Worker(new URL('./render.worker.ts',import.meta.url),{type:'module'});
  this.worker.onmessage=e=>{const cb=this.jobs.get(e.data.id);this.jobs.delete(e.data.id);if(cb)cb(e.data.bitmap);else e.data.bitmap.close();};
  this.worker.onerror=()=>onError('绘图Worker发生错误，请刷新页面');
  new ResizeObserver(()=>{
   const previousWidth=canvas.width,previousHeight=canvas.height;
   const centerCol=(previousWidth/2-this.ox)/this.unit,centerRow=(previousHeight/2-this.oy)/this.rowUnit();
   const zoom=this.unit/this.fitUnit;
   const r=canvas.getBoundingClientRect(),d=Math.min(devicePixelRatio||1,Math.sqrt(1048576/Math.max(1,r.width*r.height)));
   canvas.width=Math.max(1,Math.floor(r.width*d));canvas.height=Math.max(1,Math.floor(r.height*d));
   if(this.meta&&previousWidth>1&&previousHeight>1){const[h,w]=this.shape();this.fitUnit=Math.max(.00001,Math.min((canvas.width-84)/w,(canvas.height-62)/(h===1?4:h)));this.unit=Math.max(.00001,this.fitUnit*zoom);this.ox=canvas.width/2-centerCol*this.unit;this.oy=canvas.height/2-centerRow*this.rowUnit();this.requestDraw();}
   else this.fit();this.drawBar();this.hideHover();
  }).observe(canvas);
  canvas.addEventListener('wheel',e=>{e.preventDefault();const p=this.point(e);this.zoom(e.deltaY<0?1.3:1/1.3,p.x,p.y);},{passive:false});
  canvas.addEventListener('pointerdown',e=>{this.hideHover();this.dragging=false;const p=this.point(e);this.start={...p,ox:this.ox,oy:this.oy};canvas.setPointerCapture(e.pointerId);});
  canvas.addEventListener('pointermove',e=>{const p=this.point(e);this.hoverPoint={x:e.clientX,y:e.clientY};if(this.start){if(Math.hypot(p.x-this.start.x,p.y-this.start.y)>4)this.dragging=true;if(this.dragging){this.hideHover();this.ox=this.start.ox+p.x-this.start.x;this.oy=this.start.oy+p.y-this.start.y;this.requestDraw();return;}}this.hover(p.x,p.y);});
  canvas.addEventListener('pointerup',e=>{if(this.start&&!this.dragging){const p=this.point(e);this.hover(p.x,p.y,0);}this.start=null;this.dragging=false;});
  canvas.addEventListener('pointercancel',()=>{this.start=null;this.dragging=false;});
  canvas.addEventListener('pointerleave',()=>this.hideHover());
  canvas.addEventListener('blur',()=>this.hideHover());
  new ResizeObserver(()=>this.drawBar()).observe(bar);
  mini.addEventListener('click',e=>{if(!this.meta)return;const rect=mini.getBoundingClientRect(),[h,w]=this.shape();const box=this.miniBox();const mx=(e.clientX-rect.left)*mini.width/rect.width,my=(e.clientY-rect.top)*mini.height/rect.height;const c=Math.max(0,Math.min(w,(mx-box.x)/box.w*w)),r=Math.max(0,Math.min(h,(my-box.y)/box.h*h));this.ox=this.canvas.width/2-c*this.unit;this.oy=this.canvas.height/2-r*this.rowUnit();this.requestDraw();});
 }
 shape():[number,number]{if(!this.meta)return[1,1];const s=this.meta.shape.length===1?[1,this.meta.shape[0]]:this.meta.shape;return this.transpose?[s[1],s[0]]:[s[0],s[1]];}
 private rowUnit(){return this.meta?.shape.length===1&&!this.transpose?Math.max(this.unit,36):this.unit;}
 private point(e:PointerEvent|WheelEvent){const r=this.canvas.getBoundingClientRect();return{x:(e.clientX-r.left)*this.canvas.width/r.width,y:(e.clientY-r.top)*this.canvas.height/r.height};}
 set(meta:TensorMeta|null){this.hideHover();this.generation++;this.sequence++;window.clearTimeout(this.hoverTimer);for(const c of this.pending.values())c.abort();this.pending.clear();this.meta=meta;this.selected=null;this.wanted.clear();this.distribution=null;this.options.causal=meta?.causal||false;this.options.transpose=this.transpose;this.fit();}
 setStyle(){this.options.transpose=this.transpose;this.drawBar();this.requestDraw();}
 fit(){this.hideHover();if(!this.meta){this.requestDraw();return;}const[h,w]=this.shape();this.fitUnit=Math.min((this.canvas.width-84)/w,(this.canvas.height-62)/(h===1?4:h));this.unit=Math.max(0.00001,this.fitUnit);this.ox=54+(this.canvas.width-84-w*this.unit)/2;this.oy=24+(this.canvas.height-62-h*this.rowUnit())/2;this.drawBar();this.requestDraw();}
 zoom(f:number,x=this.canvas.width/2,y=this.canvas.height/2){this.hideHover();const u=Math.max(this.fitUnit*.3,Math.min(50,this.unit*f)),ratio=u/this.unit;this.ox=x-(x-this.ox)*ratio;this.oy=y-(y-this.oy)*ratio;this.unit=u;this.requestDraw();}
 private requestDraw(){if(!this.frame)this.frame=requestAnimationFrame(()=>{this.frame=0;this.draw();});}
 private key(row:number,col:number,step:number){return`${this.meta!.id}|${this.transpose}|${this.reducer}|${row}|${col}|${step}`;}
 private style(){return JSON.stringify(this.options);}
 private paint(tile:Tile){const style=this.style();if(tile.painting||tile.style===style)return;tile.painting=true;const generation=this.generation,id=++this.job;
  this.jobs.set(id,bitmap=>{tile.painting=false;if(generation!==this.generation||!this.meta){bitmap.close();return;}tile.bitmap?.close();tile.bitmap=bitmap;tile.style=style;this.requestDraw();});
  const buffer=tile.values.buffer.slice(0);this.worker.postMessage({id,buffer,rows:tile.rows,cols:tile.cols,row:tile.row,col:tile.col,step:tile.step,options:this.options},[buffer]);
 }
 private load(key:string,row:number,col:number,step:number){
  if(this.pending.size>=2||this.pending.has(key)||this.tiles.has(key)||!this.meta)return;
  const ctl=new AbortController();this.pending.set(key,ctl);const generation=this.generation;
  const params=new URLSearchParams({snapshot:this.snapshot,row:String(row),col:String(col),step:String(step),transpose:String(this.transpose),reducer:this.reducer});
  fetch(`/api/tile/${this.meta.id}?${params}`,{signal:ctl.signal}).then(async r=>{if(!r.ok)throw new Error((await r.json()).detail||'图块读取失败');const rows=Number(r.headers.get('X-Tile-Rows')),cols=Number(r.headers.get('X-Tile-Cols')),values=new Float32Array(await r.arrayBuffer());
   if(generation!==this.generation)return;const tile:Tile={row,col,step,rows,cols,values,bitmap:null,style:'',painting:false};this.tiles.set(key,tile);this.paint(tile);this.trim();
  }).catch(e=>{if(e.name!=='AbortError')this.onError(String(e.message));}).finally(()=>{if(this.pending.get(key)===ctl)this.pending.delete(key);this.requestDraw();});
 }
 private trim(){let bytes=0;for(const t of this.tiles.values())bytes+=t.values.byteLength+(t.bitmap?t.rows*t.cols*4:0);for(const [k,t]of this.tiles){if(bytes<=128*2**20)break;if(this.wanted.has(k))continue;this.tiles.delete(k);bytes-=t.values.byteLength+(t.bitmap?t.rows*t.cols*4:0);t.bitmap?.close();}}
 private miniBox(){const[h,w]=this.shape(),scale=Math.min((this.mini.width-10)/w,(this.mini.height-10)/Math.max(h,8));return{x:(this.mini.width-w*scale)/2,y:(this.mini.height-Math.max(4,h*scale))/2,w:w*scale,h:Math.max(4,h*scale)};}
 private draw(){const ctx=this.ctx,W=this.canvas.width,H=this.canvas.height;ctx.clearRect(0,0,W,H);ctx.fillStyle='#fff';ctx.fillRect(0,0,W,H);
  if(this.rangePending&&this.meta){ctx.fillStyle='#798199';ctx.font='13px Segoe UI';ctx.textAlign='center';ctx.fillText('正在分块计算全量范围…',W/2,H/2);return;}
  if(!this.meta){ctx.fillStyle='#798199';ctx.font='14px Segoe UI';ctx.textAlign='center';ctx.fillText('选择已采集张量，或导入本地 npy 文件',W/2,H/2);this.mini.getContext('2d')!.clearRect(0,0,this.mini.width,this.mini.height);return;}
  const[h,w]=this.shape(),step=2**Math.max(0,Math.ceil(Math.log2(1/this.unit))),span=step*256,ru=this.rowUnit();
  const r0=Math.max(0,Math.floor((22-this.oy)/ru)),c0=Math.max(0,Math.floor((50-this.ox)/this.unit)),r1=Math.min(h,Math.ceil((H-34-this.oy)/ru)),c1=Math.min(w,Math.ceil((W-22-this.ox)/this.unit));
  const requests:{key:string,row:number,col:number,step:number}[]=[];
  for(let r=Math.floor(r0/span)*span;r<r1;r+=span)for(let c=Math.floor(c0/span)*span;c<c1;c+=span)requests.push({key:this.key(r,c,step),row:r,col:c,step});
  const miniStep=2**Math.max(0,Math.ceil(Math.log2(Math.max(h,w)/256)));const mk=this.key(0,0,miniStep);requests.push({key:mk,row:0,col:0,step:miniStep});
  this.wanted=new Set(requests.map(t=>t.key));for(const[k,c]of this.pending)if(!this.wanted.has(k)){c.abort();this.pending.delete(k);}
  ctx.save();ctx.beginPath();ctx.rect(50,22,Math.max(1,W-72),Math.max(1,H-56));ctx.clip();ctx.imageSmoothingEnabled=false;
  ctx.fillStyle='#f3f4f9';ctx.fillRect(this.ox,this.oy,w*this.unit,h*ru);
  for(const item of requests){if(item.step!==step)continue;const t=this.tiles.get(item.key);if(t){this.tiles.delete(item.key);this.tiles.set(item.key,t);this.paint(t);if(t.bitmap)ctx.drawImage(t.bitmap,this.ox+t.col*this.unit,this.oy+t.row*ru,t.cols*t.step*this.unit,t.rows*t.step*ru);}}
  if(this.unit>=8&&ru>=8){ctx.strokeStyle='rgba(50,58,95,.18)';ctx.lineWidth=.5;ctx.beginPath();for(let c=c0;c<=c1;c++){const x=this.ox+c*this.unit;ctx.moveTo(x,this.oy+r0*ru);ctx.lineTo(x,this.oy+r1*ru);}for(let r=r0;r<=r1;r++){const y=this.oy+r*ru;ctx.moveTo(this.ox+c0*this.unit,y);ctx.lineTo(this.ox+c1*this.unit,y);}ctx.stroke();}
  if(this.selected){ctx.strokeStyle='#f28c35';ctx.lineWidth=2;ctx.strokeRect(this.ox+this.selected.col*this.unit,this.oy+this.selected.row*ru,Math.max(3,this.unit),Math.max(3,ru));}ctx.restore();
  const axes=this.meta.axes.length===1?['Index','Index']:this.meta.axes;
  drawAxes(ctx,W,H,this.ox,this.oy,this.unit,ru,h,w,this.transpose?[axes[1],axes[0]]:axes,this.axisFocus);
  const miniCtx=this.mini.getContext('2d')!,box=this.miniBox();miniCtx.clearRect(0,0,this.mini.width,this.mini.height);const mt=this.tiles.get(mk);if(mt){this.paint(mt);if(mt.bitmap)miniCtx.drawImage(mt.bitmap,box.x,box.y,box.w,box.h);}miniCtx.strokeStyle='#dedfed';miniCtx.strokeRect(box.x,box.y,box.w,box.h);miniCtx.strokeStyle='#6452d9';miniCtx.lineWidth=2;miniCtx.strokeRect(box.x+c0/w*box.w,box.y+r0/h*box.h,Math.max(2,(c1-c0)/w*box.w),Math.max(2,(r1-r0)/h*box.h));
  const unique=[...new Map(requests.map(r=>[r.key,r])).values()];for(const r of unique)if(!this.tiles.has(r.key))this.load(r.key,r.row,r.col,r.step);
  this.onView({step,row:r0,col:c0,rows:Math.max(0,r1-r0),cols:Math.max(0,c1-c0),zoom:this.unit/this.fitUnit*100,busy:this.pending.size>0});
 }
 private hideHover(){this.sequence++;this.hoverKey='';if(this.axisFocus){this.axisFocus=null;this.requestDraw();}window.clearTimeout(this.hoverTimer);this.axisQueries.cancel();this.tooltip.hide();}
 private hover(x:number,y:number,delay=80){
  if(!this.meta||this.rangePending){this.hideHover();return;}const[h,w]=this.shape();
  const target=hoverTarget(x,y,this.canvas.width,this.canvas.height,this.ox,this.oy,this.unit,this.rowUnit(),h,w);
  if(!target){this.hideHover();return;}this.tooltip.move(this.hoverPoint.x,this.hoverPoint.y);
  const key=JSON.stringify(target);if(key===this.hoverKey)return;this.hideHover();this.hoverKey=key;
  this.axisFocus=target;this.requestDraw();
  const id=this.meta.id,seq=this.sequence,trans=this.transpose,snapshot=this.snapshot;
  const valid=()=>seq===this.sequence&&id===this.meta?.id&&snapshot===this.snapshot&&trans===this.transpose;
  this.hoverTimer=window.setTimeout(async()=>{
   const url=new URLSearchParams({snapshot,transpose:String(trans)});
   if(target.kind==='scalar'){
    url.set('row',String(target.row));url.set('col',String(target.col));
    try{const r=await fetch(`/api/scalar/${id}?${url}`);if(!r.ok)return;const scalar=await r.json();if(!valid())return;
     this.selected={row:target.row,col:target.col};this.onInspect(scalar);this.requestDraw();
     this.tooltip.show('原始标量',[[`行 / 列`,`${scalar.row} / ${scalar.col}`],['值',scalar.value],['dtype',scalar.dtype],['状态',scalar.masked?'Causal mask 遮罩':'有效坐标']],this.hoverPoint.x,this.hoverPoint.y);
    }catch{}
   }else{
    url.set('axis',target.kind);url.set('index',String(target.index));const label=target.kind==='row'?'行':'列';
    this.tooltip.show(`${label} ${target.index} · 全维统计`,[['状态','分块读取中…']],this.hoverPoint.x,this.hoverPoint.y);
    this.axisQueries.request(`/api/statistics/${id}?${url}`,data=>{if(!valid())return;
     const fmt=(v:number|null)=>v===null?'无有效数值':Number(v).toPrecision(7);
     this.tooltip.show(`${label} ${target.index} · 整${label}统计`,data.error?[['状态','统计读取失败']]:[['最小 / 最大',`${fmt(data.min)} / ${fmt(data.max)}`],['均值',fmt(data.mean)],['总体方差 (ddof=0)',fmt(data.variance)],['有效 / 总数',`${data.count} / ${data.total}`],['排除 mask / 非有限值',`${data.masked_count} / ${data.nonfinite_count}`]],this.hoverPoint.x,this.hoverPoint.y);
    });
   }
  },target.kind==='scalar'?delay:220);
 }
 drawBar(){
  const rect=this.bar.getBoundingClientRect(),d=Math.min(devicePixelRatio||1,2),W=Math.max(96,rect.width),H=Math.max(60,rect.height);
  this.bar.width=Math.round(W*d);this.bar.height=Math.round(H*d);const c=this.bar.getContext('2d')!;c.scale(d,d);c.clearRect(0,0,W,H);
  const top=10,height=H-20,x=32,width=16;
  const hist=this.distribution?.histograms[this.options.scale];
  if(hist){const max=Math.max(...hist.counts,1);c.fillStyle='#a59acb';for(let i=0;i<hist.counts.length;i++){
   const a=Math.max(0,Math.min(1,fraction(hist.edges[i],this.options))),b=Math.max(0,Math.min(1,fraction(hist.edges[i+1],this.options)));
   const len=26*Math.log1p(hist.counts[i])/Math.log1p(max);if(b>a)c.fillRect(x-3-len,top+(1-b)*height,len,Math.max(1,(b-a)*height));
  }}
  for(let y=0;y<height;y++){const[r,g,b]=color(valueAt(1-y/(height-1),this.options),this.options);c.fillStyle=`rgb(${r},${g},${b})`;c.fillRect(x,top+y,width,1);}
  c.strokeStyle='#cdd3e1';c.strokeRect(x,top,width,height);c.fillStyle='#596278';c.strokeStyle='#7b8396';c.font='10px Segoe UI';c.textBaseline='middle';c.textAlign='left';
  const ticks=colorTicks(this.options,height);for(const value of ticks){const y=top+(1-fraction(value,this.options))*height;c.beginPath();c.moveTo(x+width,y);c.lineTo(x+width+5,y);c.stroke();c.fillText(formatValue(value),x+width+8,y);}
  this.bar.setAttribute('aria-label',`${this.options.scale==='log'?'Signed log':'Linear'} 色标；刻度 ${ticks.map(formatValue).join('，')}；左侧为全量分箱频数，对数长度；τ=${threshold(this.options)}`);
 }
 clearCache(){for(const t of this.tiles.values())t.bitmap?.close();this.tiles.clear();this.requestDraw();}
 exportPng(){const a=document.createElement('a');a.href=this.canvas.toDataURL('image/png');a.download=(this.meta?.id||'tensor')+'-viewport.png';a.click();}
 currentSelection(){return this.selected;}
}
