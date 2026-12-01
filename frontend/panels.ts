type Widths={nav_width:number,inspector_width:number};
const DEFAULTS:Widths={nav_width:260,inspector_width:296};
const MIN_NAV=180,MIN_INSPECTOR=220,MAX_PANEL=600,MIN_MAIN=320,SPLIT=6;
const clamp=(n:number,min:number,max:number)=>Math.max(min,Math.min(n,Math.max(min,max)));

/** CSS Grid columns stay bounded; only tiny preferences are persisted, not plot data. */
export function setupResizablePanels(workspace:HTMLElement,onError:(s:string)=>void){
 let preferred={...DEFAULTS},effective={...DEFAULTS},revision=0,saveTimer=0;
 const handles={nav_width:workspace.querySelector<HTMLElement>('#resize-nav')!,inspector_width:workspace.querySelector<HTMLElement>('#resize-inspector')!};
 function maximum(side:keyof Widths){
  const hidden=workspace.classList.contains('nav-hidden');
  return Math.max(side==='nav_width'?MIN_NAV:MIN_INSPECTOR,
   Math.min(MAX_PANEL,workspace.clientWidth-MIN_MAIN-(hidden?SPLIT:2*SPLIT)-(side==='nav_width'?effective.inspector_width:hidden?0:effective.nav_width)));
 }
 function layout(){
  const hidden=workspace.classList.contains('nav-hidden');
  const budget=Math.max(MIN_INSPECTOR+(hidden?0:MIN_NAV),workspace.clientWidth-MIN_MAIN-(hidden?SPLIT:2*SPLIT));
  let nav=clamp(preferred.nav_width,MIN_NAV,MAX_PANEL),inspector=clamp(preferred.inspector_width,MIN_INSPECTOR,MAX_PANEL);
  if(hidden)inspector=Math.min(inspector,budget);
  else if(nav+inspector>budget){
   const spare=Math.max(0,budget-MIN_NAV-MIN_INSPECTOR),wanted=nav-MIN_NAV+inspector-MIN_INSPECTOR;
   nav=MIN_NAV+(wanted?spare*(nav-MIN_NAV)/wanted:0);inspector=budget-nav;
  }
  effective={nav_width:Math.round(nav),inspector_width:Math.round(inspector)};
  workspace.style.setProperty('--panel-nav-width',effective.nav_width+'px');
  workspace.style.setProperty('--panel-inspector-width',effective.inspector_width+'px');
  for(const side of Object.keys(handles) as (keyof Widths)[]){const handle=handles[side];handle.setAttribute('aria-valuenow',String(effective[side]));handle.setAttribute('aria-valuemax',String(Math.floor(maximum(side))));handle.setAttribute('aria-valuetext',`${effective[side]} 像素`);}
 }
 function save(){
  window.clearTimeout(saveTimer);const data={...preferred};
  saveTimer=window.setTimeout(()=>{fetch('/api/layout',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}).then(r=>{if(!r.ok)throw new Error();}).catch(()=>onError('侧栏宽度暂未保存；当前拖拽仍可使用。'));},180);
 }
 for(const side of Object.keys(handles) as (keyof Widths)[]){
  const handle=handles[side],minimum=side==='nav_width'?MIN_NAV:MIN_INSPECTOR;
  let drag:{pointer:number,x:number,width:number}|null=null,frame=0,target=0;
  function update(width:number){const other=side==='nav_width'?'inspector_width':'nav_width';preferred[other]=effective[other];preferred[side]=clamp(Math.round(width),minimum,maximum(side));layout();}
  function finish(){if(!drag)return;if(frame){cancelAnimationFrame(frame);frame=0;update(target);}drag=null;document.body.classList.remove('resizing-panels');save();}
  handle.addEventListener('pointerdown',e=>{if(e.button!==0)return;e.preventDefault();revision++;drag={pointer:e.pointerId,x:e.clientX,width:effective[side]};target=drag.width;handle.setPointerCapture(e.pointerId);document.body.classList.add('resizing-panels');});
  handle.addEventListener('pointermove',e=>{if(!drag||drag.pointer!==e.pointerId)return;target=drag.width+(e.clientX-drag.x)*(side==='nav_width'?1:-1);if(!frame)frame=requestAnimationFrame(()=>{frame=0;update(target);});});
  handle.addEventListener('pointerup',finish);handle.addEventListener('pointercancel',finish);handle.addEventListener('lostpointercapture',finish);
  handle.addEventListener('dblclick',()=>{revision++;preferred[side]=DEFAULTS[side];layout();save();});
  handle.addEventListener('keydown',e=>{if(!['ArrowLeft','ArrowRight','Home','End','Enter'].includes(e.key))return;e.preventDefault();revision++;
   if(e.key==='Enter'){preferred[side]=DEFAULTS[side];layout();}
   else update(e.key==='Home'?minimum:e.key==='End'?maximum(side):effective[side]+(e.key==='ArrowRight'?1:-1)*(side==='nav_width'?1:-1)*(e.shiftKey?50:10));
   save();
  });
 }
 new ResizeObserver(layout).observe(workspace);
 new MutationObserver(layout).observe(workspace,{attributes:true,attributeFilter:['class']});
 layout();
 fetch('/api/layout').then(r=>{if(!r.ok)throw new Error();return r.json();}).then((data:Widths)=>{if(revision===0&&Number.isFinite(data.nav_width)&&Number.isFinite(data.inspector_width)){preferred=data;layout();}}).catch(()=>{});
}
