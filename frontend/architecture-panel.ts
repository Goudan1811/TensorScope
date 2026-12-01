import {buildGraph,locateTensor,locationText,canonicalOperator,type Context,type Graph,type Level} from './architecture';
const esc=(s:string)=>s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));
let sequence=0;
export function graphMarkup(graph:Graph,c:Context){
 const arrow='architecture-arrow-'+(++sequence),available=new Set(c.tensors.map(t=>t.id)),owner=canonicalOperator(c.operator,c.head);
 const lines=graph.edges.map(e=>{
  const a=graph.nodes.find(n=>n.id===e.from)!,b=graph.nodes.find(n=>n.id===e.to)!;let d:string;
  if(e.via!==undefined){const side=e.via<a.y?-1:1,endSide=e.via<b.y?-1:1;d=`M${a.x},${a.y+side*18} V${e.via} H${b.x} V${b.y+endSide*18}`;}
  else if(Math.abs(a.x-b.x)<1){const sign=b.y>a.y?1:-1;d=`M${a.x},${a.y+sign*18} V${b.y-sign*18}`;}
  else{const sign=b.x>a.x?1:-1,x1=a.x+sign*(a.width||96)/2,x2=b.x-sign*(b.width||96)/2,m=(x1+x2)/2;d=`M${x1},${a.y} H${m} V${b.y} H${x2}`;}
  return `<path d="${d}" class="${e.residual?'architecture-residual':''}" marker-end="url(#${arrow})"/>`;
 }).join('');
 const nodes=graph.nodes.map((n,i)=>{
  const exact=n.target===c.active,operator=!!n.target&&canonicalOperator(n.target,c.head)===owner,missing=!!n.target&&!available.has(n.target);
  return `<button class="architecture-node ${exact?'is-active':''} ${operator?'is-operator':''} ${n.location?'is-location':''} ${missing?'is-missing':''}" data-graph-node="${i}" style="left:${n.x}px;top:${n.y}px;width:${n.width||96}px" title="${esc(n.label+(n.target?' · '+n.target:'')+(missing?' · 原始数据未采集':'')+(n.level?' · 点击进入下一级':''))}" ${exact?'aria-current="true"':''}><span>${esc(n.label)}</span>${n.caption?`<small>${esc(n.caption)}</small>`:''}${missing?'<small>未采集</small>':''}</button>`;
 }).join('');
 return `<div class="architecture-diagram" style="width:${graph.width}px;height:${graph.height}px" aria-label="${esc(graph.title)}"><svg width="${graph.width}" height="${graph.height}" aria-hidden="true"><defs><marker id="${arrow}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 Z"/></marker></defs><g>${lines}</g></svg>${nodes}</div><p class="architecture-note">${esc(graph.note)}</p>`;
}
export function mountGraph(host:HTMLElement,graph:Graph,c:Context,onSelect:(id:string,level?:Level)=>void,fit=false){
 host.innerHTML=graphMarkup(graph,c);
 if(fit){
  const diagram=host.querySelector<HTMLElement>('.architecture-diagram')!,frame=document.createElement('div');frame.className='architecture-fit-frame';diagram.before(frame);frame.append(diagram);
  const resize=()=>{const scale=Math.min(1,Math.max(.4,(host.clientWidth-12)/graph.width));diagram.style.transform=`scale(${scale})`;diagram.style.transformOrigin='top left';frame.style.width=graph.width*scale+'px';frame.style.height=graph.height*scale+'px';};resize();
  const observer=new ResizeObserver(resize);observer.observe(host);host.closest('dialog')?.addEventListener('close',()=>observer.disconnect(),{once:true});
 }
 host.querySelectorAll<HTMLElement>('[data-graph-node]').forEach(el=>el.onclick=()=>{const node=graph.nodes[Number(el.dataset.graphNode)];if(node.target)onSelect(node.target,node.level);});
}
export class ArchitecturePanel {
 level:Level='detail';private context:Context|null=null;private controls:HTMLElement;private body:HTMLElement;
 constructor(private root:HTMLElement,private choose:(id:string)=>void,private overview:(context:Context)=>void){
  this.controls=document.createElement('div');this.controls.className='architecture-controls';this.controls.id='architecture-controls';
  this.body=document.createElement('div');this.body.id='architecture-body';
  const scroll=root.querySelector<HTMLElement>('.flow-scroll')!;root.insertBefore(this.controls,scroll);scroll.append(this.body);
 }
 setEnabled(enabled:boolean){this.root.classList.toggle('with-architecture',enabled);this.controls.hidden=!enabled;this.body.hidden=!enabled;this.root.querySelector<HTMLElement>('#flow-inner')!.hidden=enabled;}
 update(c:Context){this.context=c;if(locateTensor(c.active).region!=='block'&&locateTensor(c.operator).region!=='block'&&this.level!=='model')this.level='detail';this.setEnabled(true);this.render();}
 select(id:string,next?:Level){if(next)this.level=next;this.choose(id);}
 private render(){
  const c=this.context!;const location=locateTensor(c.active),inside=location.region==='block'||locateTensor(c.operator).region==='block';
  const labels:[Level,string][]=[['model','全模型'],['block',`Block ${String(c.layer).padStart(2,'0')}`],['attention','Attention'],['ffn','FFN'],['detail','当前算子']];
  this.controls.innerHTML=`<div class="architecture-levels" role="toolbar" aria-label="架构层级">${labels.map(([key,label])=>`<button data-architecture-level="${key}" class="${this.level===key?'selected':''}" aria-pressed="${this.level===key}" ${(key==='block'||key==='attention'||key==='ffn')&&!inside?'disabled':''}>${label}</button>`).join('')}</div><button id="architecture-overview" title="同时查看全模型、块内结构和模块计算图">架构总览 ↗</button>`;
  this.controls.querySelectorAll<HTMLElement>('[data-architecture-level]').forEach(el=>el.onclick=()=>{this.level=el.dataset.architectureLevel as Level;this.render();});
  this.controls.querySelector<HTMLElement>('#architecture-overview')!.onclick=()=>this.overview(c);
  const graph=buildGraph(this.level,c),path=locationText(c);
  const name=this.root.querySelector<HTMLElement>('#flow-name')!;name.textContent=graph.title;
  const locationLabel=this.root.querySelector<HTMLElement>('#gqa')!;locationLabel.textContent=path;locationLabel.title='当前张量位置：'+path;
  this.body.innerHTML='<div id="architecture-heads"></div><div id="architecture-graph"></div>';
  const headHost=this.body.querySelector<HTMLElement>('#architecture-heads')!;
  const isAttention=this.level==='attention'||this.level==='detail'&&locateTensor(c.operator).module==='Attention';
  if(isAttention&&inside){
   const q=c.structure.q_heads||16,kv=c.structure.kv_heads||8,group=q/kv;
   headHost.innerHTML=`<span>Q头 → KV头</span>${Array.from({length:q},(_,h)=>`<button data-architecture-head="${h}" class="${h===c.head?'selected':''}" aria-pressed="${h===c.head}" title="查询头h=${h}共享KV头g=${Math.floor(h/group)}">${h}→${Math.floor(h/group)}</button>`).join('')}`;
   headHost.querySelectorAll<HTMLElement>('[data-architecture-head]').forEach(el=>el.onclick=()=>{this.level='attention';this.select(`b${String(c.layer).padStart(2,'0')}.h${String(el.dataset.architectureHead).padStart(2,'0')}.p`);});
  }else headHost.hidden=true;
  mountGraph(this.body.querySelector<HTMLElement>('#architecture-graph')!,graph,c,(id,level)=>this.select(id,level));
 }
 renderOverview(host:HTMLElement,c:Context,done:()=>void){
  const loc=locateTensor(c.active);const levels:Level[]=loc.region==='block'?['model','block',loc.module==='FFN'?'ffn':loc.module==='Attention'?'attention':'detail']:['model','detail'];
  host.innerHTML=`<p class="small-note">${esc(locationText(c))}</p><p class="small-note">紫色为当前位置，橙色边框为当前原始张量；点击节点返回工作台并查看对应张量。虚线表示残差连接。</p>${levels.map((level,i)=>`<section class="architecture-overview-section"><h3>${esc(buildGraph(level,c).title)}</h3><div class="architecture-overview-graph" data-overview-graph="${i}"></div></section>`).join('')}`;
  host.querySelectorAll<HTMLElement>('[data-overview-graph]').forEach((el,i)=>mountGraph(el,buildGraph(levels[i],c),c,(id,level)=>{this.select(id,level||levels[i]);done();},true));
 }
}
