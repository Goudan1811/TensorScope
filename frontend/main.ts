import './assets/icons.css';
import './style.css';
import {Viewer,type TensorMeta,type Statistics} from './viewer';
import {formatValue,threshold} from './color';
import {TreeState} from './tree-state';
import {paletteHelp,reducerHelp} from './display-help';
import {tokenLines} from './token-display';
import {weightNotation} from './notation';
import {setupResizablePanels} from './panels';
import {realTree,realTabs} from './real';
import {ArchitecturePanel} from './architecture-panel';
import type {Context as ArchitectureContext} from './architecture';
type Session={version:string,snapshot:{id:string,label:string,dtype:string,source?:string,mode?:string,tokens?:number},structure:{model?:string,blocks:number,q_heads?:number,kv_heads?:number,head_dim?:number},tensors:TensorMeta[],default_demo:Record<string,unknown>,available_scope:string};
const isReal=()=>session?.snapshot.source==='huggingface';
const icon=(name:string)=>`<i class="ph ph-${name}" aria-hidden="true"></i>`;
const esc=(s:unknown)=>String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));
const $=<T extends HTMLElement=HTMLElement>(s:string)=>document.querySelector<T>(s)!;
let session:Session;let active='b07.p',operator='b07.p',layer=7,head=5,module='attention';let available:TensorMeta[]=[];
let currentViewport={row:0,col:0,rows:1024,cols:1024};let autoRange=true;let statusTimer=0;
const treeState=new TreeState();let treeScope='';let statsSequence=0;let statsController:AbortController|null=null;
document.querySelector('#app')!.innerHTML=`
<header class="brandbar"><div class="brand">${icon('cube')}<strong>TensorScope</strong></div><span class="brand-divider"></span><span class="workbench">Tensor Workbench <span class="muted">/ 张量工作台</span></span><span class="brand-note">本地张量观察 · 离线优先</span><span class="sample-badge">合成验证数据 · 非真实模型</span><button class="icon-button" id="help" title="使用帮助">${icon('question')}</button></header>
<section class="modelbar"><label>模型结构 <select id="model"><option>Qwen3-0.6B</option></select></label><label class="snapshot-label">快照 <select id="snapshot"><option value="synthetic">合成验证样例 · 1024 tokens · FP32</option><option value="qwen">Qwen3-0.6B · BF16 完整快照（待接入）</option></select></label><button id="capture" class="primary">${icon('plus-circle')}新建采集</button></section>
<nav class="toolbar"><button id="toggle-nav" aria-pressed="true" class="toggle active">${icon('sidebar-simple')}导航</button><button id="toggle-flow" aria-pressed="true" class="toggle active">${icon('tree-structure')}流程图</button><span class="tool-divider"></span><span class="section-tab">${icon('squares-four')}张量视图</span><span class="toolbar-spacer"></span><button id="model-assets">${icon('database')}模型导入</button><button id="import">${icon('folder-open')}导入 NPY</button><button id="export">${icon('export')}导出</button><button id="settings">${icon('sliders-horizontal')}资源设置</button><button id="exit" title="停止本地服务">${icon('power')}</button></nav>
<div class="workspace"><aside class="sidebar" id="sidebar"><div class="pane-title">模型结构<button id="collapse-nav" class="text-button">收起 ${icon('caret-left')}</button></div><div class="tree" id="tree"></div><div class="sidebar-note">16 Q heads · 8 KV heads<br><span>头编号从 0 开始；此阶段仅 Block 07 / Head 05 为合成观测样例</span></div></aside>
<div class="panel-resizer nav-resizer" id="resize-nav" role="separator" aria-orientation="vertical" aria-label="调整模型结构栏宽度" aria-valuemin="180" tabindex="0" title="拖动调整模型结构栏宽度；方向键微调，双击恢复默认"></div><main class="center"><section class="flow-pane" id="flow-pane"><div class="flow-header"><strong>计算流程 · <span id="flow-name">Attention</span></strong><span class="gqa" id="gqa">Q05 → shared KV02</span><button id="collapse-flow" class="text-button">收起 ${icon('caret-up')}</button></div><div class="flow-scroll"><div class="flow-inner" id="flow-inner"><canvas id="flow-lines"></canvas><div id="flow-nodes"></div></div></div></section>
<div class="breadcrumb" id="breadcrumb">Block 07 <b>›</b> Attention <b>›</b> Head 05 <b>›</b> P</div><div class="tensor-tabs" id="tensor-tabs"></div>
<div class="matrix-heading"><div><h1 id="matrix-title">正在加载张量…</h1><div id="matrix-subtitle">第一次启动会生成独立合成验证数据，请稍候</div></div><button id="transpose" class="small-button" aria-pressed="false">${icon('arrows-down-up')}转置</button></div>
<section class="mapping-area"><div class="plot-wrap"><canvas id="mapping" aria-label="张量二维热力图，可滚轮缩放、拖动平移、点击读取精确标量"></canvas><div id="empty-state" hidden></div><div id="plot-notice" class="plot-notice">正在读取</div></div><div class="colorbar-area"><div id="colorbar-mode" class="colorbar-caption">Linear</div><span id="color-max" hidden>1</span><canvas id="colorbar" width="116" height="400" aria-label="数值色标与分布频数"></canvas><span id="color-min" hidden>0</span></div></section>
<div class="plot-controls"><button id="zoom-out" title="缩小">${icon('minus')}</button><span id="zoom-value">100%</span><button id="zoom-in" title="放大">${icon('plus')}</button><button id="fit">${icon('corners-out')}适配视图</button><span id="lod-label">LOD</span><span class="control-hint">滚轮缩放 · 拖动平移 · 点击/悬停查值</span></div></main>
<div class="panel-resizer inspector-resizer" id="resize-inspector" role="separator" aria-orientation="vertical" aria-label="调整数据检查栏宽度" aria-valuemin="220" tabindex="0" title="拖动调整数据检查栏宽度；方向键微调，双击恢复默认"></div><aside class="inspector"><div class="pane-title">数据检查 <span class="muted">/ Inspector</span></div><dl class="data-table"><div><dt>Row <span id="row-axis">(query)</span></dt><dd id="inspect-row">—</dd></div><div><dt>Column <span id="col-axis">(key)</span></dt><dd id="inspect-col">—</dd></div><div class="value-row"><dt>Value</dt><dd id="inspect-value">悬停以读取</dd></div><div><dt>dtype</dt><dd id="inspect-dtype">—</dd></div><div><dt>shape</dt><dd id="inspect-shape">—</dd></div><div><dt>source</dt><dd id="inspect-source">合成验证数据</dd></div></dl><div id="mask-state" class="mask-state">选择图中的一个元素</div><div id="exact-note" class="small-note">精确值来自原始张量，不从颜色反推。</div>
<section class="scale-panel"><h2>Color scale <span class="muted">/ 色标</span></h2><div class="segmented"><button id="linear" class="selected">${icon('radio-button')}Linear</button><button id="log">${icon('circle')}Log / signed</button></div><label class="field-label">范围模式 <span id="stats-method"></span></label><div class="segmented"><button id="auto" class="selected">Auto</button><button id="manual">Manual</button></div><div class="range-inputs"><label>Min<input id="min" type="number" step="any" value="0"></label><label>Max<input id="max" type="number" step="any" value="1"></label></div><label class="field-label" for="palette">Colormap</label><select id="palette" aria-describedby="palette-help"><option value="indigo">Indigo · 概率/非负值</option><option value="diverging">Blue / Red · 有符号值</option></select><p id="palette-help" class="small-note display-help"></p><p id="scale-explanation" class="small-note"></p><div id="stats-summary" class="small-note stats-summary"></div><label class="field-label" for="reducer">缩小聚合</label><select id="reducer" aria-describedby="reducer-help"><option value="mean">Mean · 有限值均值</option><option value="maxabs">Max abs · 保留极值符号</option></select><p id="reducer-help" class="small-note display-help"></p><p class="small-note">缩小聚合只影响缩小视图和概览图；不会修改原始张量、悬停标量或行列统计。</p></section>
<section class="minimap-panel"><h2>视图概览 <span class="muted">/ Minimap</span></h2><canvas id="minimap" width="240" height="125" title="点击概览定位"></canvas><div id="view-range" class="small-note">—</div></section></aside></div>
<footer><span class="ready-dot"></span><span id="state">初始化中…</span><span class="footer-divider"></span><span id="resources">无模型推理进程</span><span class="toolbar-spacer"></span><span>阶段 1 · 离线查看器</span></footer><div id="toast" role="status" hidden></div><dialog id="dialog"><div id="dialog-content"></div></dialog><input id="file-input" type="file" accept=".npy" hidden>`;

function toast(message:string){const t=$('#toast');t.textContent=message;t.hidden=false;window.setTimeout(()=>t.hidden=true,6000);}
function dialog(title:string,body:string){$<HTMLDialogElement>('#dialog').classList.remove('architecture-dialog');$('#dialog-content').innerHTML=`<div class="dialog-header"><h2>${title}</h2><button id="dialog-close" class="icon-button" title="关闭">${icon('x')}</button></div>${body}`;$('#dialog-close').onclick=()=>$<HTMLDialogElement>('#dialog').close();$<HTMLDialogElement>('#dialog').showModal();}
const viewer=new Viewer($('#mapping'),$('#minimap'),$('#colorbar'),s=>{
 $('#inspect-row').textContent=String(s.row);$('#inspect-col').textContent=String(s.col);$('#inspect-value').textContent=s.value;$('#inspect-value').title=`原始存储字节（按源dtype字节序）：${s.bits}`;$('#inspect-dtype').textContent=s.dtype;$('#inspect-source').textContent=s.origin;
 $('#mask-state').textContent=s.masked?'Causal mask · 该元素被遮罩':'原始标量 · 有效坐标';$('#mask-state').classList.toggle('masked',s.masked);
},s=>{currentViewport={row:s.row,col:s.col,rows:s.rows,cols:s.cols};$('#zoom-value').textContent=`${Math.round(s.zoom)}%`;$('#lod-label').textContent=s.step===1?'原始单元格':`LOD · 每格 ${s.step}×${s.step}`;$('#view-range').textContent=`row: ${s.row}–${s.row+s.rows-1} · col: ${s.col}–${s.col+s.cols-1}`;$('#plot-notice').textContent=s.step===1?'原始数值层':`${s.step}×${s.step} 聚合 · 悬停读取指针处原始元素`;$('#state').textContent=s.busy?'读取图块…':'Ready · cached tiles';},toast);

function button(label:string,id:string,selected=false,description=''){return `<button class="tree-leaf ${selected?'selected':''}" data-tensor="${id}" ${description?`title="${esc(description)}" aria-label="${esc(description)}"`:''}>${icon('squares-four')}<span class="tree-leaf-label">${label}</span></button>`;}
function weightButton(id:string,route:string,selected:boolean){const n=weightNotation(id,head)!;return button(`${n.html} <span class="weight-role">${n.description}</span>`,route,selected,`${n.plain}：${n.description}权重；${n.context}；实现键 ${n.implementation}`);}
setupResizablePanels($('.workspace'),toast);
const architecture=new ArchitecturePanel($('#flow-pane'),id=>select(id),showArchitectureOverview);
function showArchitectureOverview(c:ArchitectureContext){
 dialog('模型架构总览','<div id="architecture-overview-content"></div>');$<HTMLDialogElement>('#dialog').classList.add('architecture-dialog');
 architecture.renderOverview($('#architecture-overview-content'),c,()=>$<HTMLDialogElement>('#dialog').close());
}
function renderTree(){
 treeState.remember($('#tree'),treeScope);treeScope=session.snapshot.id;
 if(isReal()){
  const tree=$('#tree'),top=tree.scrollTop;tree.innerHTML=realTree(available,layer,head,active,session.structure.blocks,session.structure.q_heads||16);treeState.restore(tree,treeScope);tree.scrollTop=top;
  tree.querySelectorAll<HTMLElement>('[data-real-id]').forEach(el=>el.onclick=()=>select(el.dataset.realId!));
  tree.querySelectorAll<HTMLElement>('[data-real-layer]').forEach(el=>el.onclick=()=>{layer=Number(el.dataset.realLayer);module='attention';select(`b${String(layer).padStart(2,'0')}.h${String(head).padStart(2,'0')}.p`);});
  const hs=$<HTMLSelectElement>('#real-head');if(hs)hs.onchange=()=>{head=Number(hs.value);select(`b${String(layer).padStart(2,'0')}.h${String(head).padStart(2,'0')}.p`);};
  const inp=$('#view-input');if(inp)inp.onclick=showInput;
  return;
 }
 const scrollTop=$('#tree').scrollTop;
 const rows=Array.from({length:28},(_,b)=>`<details class="block" data-layer="${b}" ${b===layer?'open':''}><summary>${icon('caret-right')}${icon('cube')}<span>Block ${String(b).padStart(2,'0')}</span></summary><div class="block-children">${button('Input RMSNorm',`block:${b}:norm`)}<details class="module-group" ${module==='attention'&&b===layer?'open':''}><summary>${icon('caret-right')}${icon('tree-structure')}Attention</summary><label class="head-select">Head<select data-head="${b}" aria-label="Attention head">${Array.from({length:16},(_,h)=>`<option value="${h}" ${h===head?'selected':''}>Head ${String(h).padStart(2,'0')}</option>`).join('')}</select></label><div class="head-leaves"><div class="tree-group-label">权重 / Weights</div>${['q','k','v'].map(l=>weightButton(`b07.w${l}`,`block:${b}:head-weight:${l}`,b===layer&&active===`b07.w${l}`)).join('')}<div class="tree-group-label">激活 / Activations</div>${['Q','K','V','P'].map(x=>button(x,`block:${b}:head:${x.toLowerCase()}`,b===layer&&active===`b07.${x==='P'?'p':x.toLowerCase()==='v'?'v.linear':x.toLowerCase()+'.rope'}`)).join('')}</div></details>${button('FFN',`block:${b}:ffn`)}<details class="ffn-weights" ${module==='ffn'&&b===layer?'open':''}><summary>${icon('caret-right')}${icon('squares-four')}FFN 权重</summary>${['gate','up','down'].map(l=>weightButton(`b07.ffn.${l}.weight`,`block:${b}:ffn-weight:${l}`,b===layer&&active===`b07.ffn.${l}.weight`)).join('')}</details></div></details>`).join('');
 $('#tree').innerHTML=`<div class="tree-root">${icon('cube')}<strong>Qwen3-0.6B</strong></div>${button('Embedding','embedding.sample',active==='embedding.sample')}<details open class="blocks-group"><summary>${icon('caret-right')}${icon('stack')}Blocks (28)</summary>${rows}</details>${button('Final RMSNorm','final:missing')}${button('LM Head','lm:missing')}<details class="imports-group" open><summary>${icon('caret-right')}${icon('folder-open')}验证 / 导入</summary>${button('BF16 bit reference','bf16.sample')}${available.filter(t=>t.scope==='import').map(t=>button(esc(t.name),t.id,t.id===active)).join('')}</details>`;
 treeState.restore($('#tree'),treeScope);
 $('#tree').querySelectorAll<HTMLElement>('[data-tensor]').forEach(el=>el.onclick=()=>selectTree(el.dataset.tensor!));
 $('#tree').scrollTop=scrollTop;
 $('#tree').querySelectorAll<HTMLSelectElement>('[data-head]').forEach(el=>el.onchange=()=>{layer=Number(el.dataset.head);head=Number(el.value);module='attention';select(layer===7&&head===5?'b07.p':`missing:Block ${layer} / Head ${head} / P`);});
}
function selectTree(id:string){
 if(id.startsWith('block:')){const parts=id.split(':');layer=Number(parts[1]);module=parts[2].startsWith('ffn')?'ffn':parts[2]==='norm'?'norm':'attention';const suffix=parts[3];
  const target=parts[2]==='head-weight'?`b07.w${suffix}`:parts[2]==='ffn-weight'?`b07.ffn.${suffix}.weight`:module==='ffn'?'b07.ffn.gate':module==='norm'?'b07.norm.output':suffix==='p'?'b07.p':suffix==='v'?'b07.v.linear':`b07.${suffix}.rope`;
  select(layer===7&&(module!=='attention'||head===5)?target:`missing:Block ${layer} / ${module==='attention'?'Head '+head+' / '+suffix:module}`);
 }else{module=id.startsWith('embedding')?'embedding':id.startsWith('bf16')||id.startsWith('import.')?'import':'norm';select(id);}
}
function drawFlow(){
 if(isReal()){
  architecture.update({structure:session.structure,tensors:available,active,operator,layer,head,module});flowResize=()=>{};return;
 }
 architecture.setEnabled(false);
 const flow=$('#flow-inner'),nodes=$('#flow-nodes');let defs:{id:string,label:string,x:number,y:number}[],edges:[string,string][];
 if(module==='attention'){
 defs=[{id:'b07.norm.output',label:'X',x:5,y:77},{id:'b07.q.linear',label:'q_proj',x:18,y:30},{id:'b07.k.linear',label:'k_proj',x:18,y:77},{id:'b07.v.linear',label:'v_proj',x:18,y:124},{id:'b07.q.norm',label:'Q Norm',x:31,y:30},{id:'b07.k.norm',label:'K Norm',x:31,y:77},{id:'b07.q.rope',label:'RoPE · Q',x:44,y:30},{id:'b07.k.rope',label:'RoPE · K',x:44,y:77},{id:'b07.scores',label:'QKᵀ / √128',x:59,y:57},{id:'b07.masked',label:'Mask',x:70,y:57},{id:'b07.p',label:'Softmax → P',x:82,y:57},{id:'b07.pv',label:'PV',x:94,y:90}];
 edges=[['b07.norm.output','b07.q.linear'],['b07.norm.output','b07.k.linear'],['b07.norm.output','b07.v.linear'],['b07.q.linear','b07.q.norm'],['b07.k.linear','b07.k.norm'],['b07.q.norm','b07.q.rope'],['b07.k.norm','b07.k.rope'],['b07.q.rope','b07.scores'],['b07.k.rope','b07.scores'],['b07.scores','b07.masked'],['b07.masked','b07.p'],['b07.p','b07.pv'],['b07.v.linear','b07.pv']];
 }else if(module==='ffn'){
 defs=[{id:'b07.norm.output',label:'X',x:7,y:75},{id:'b07.ffn.gate',label:'gate_proj',x:29,y:38},{id:'b07.ffn.up',label:'up_proj',x:29,y:112},{id:'b07.ffn.silu',label:'SiLU',x:50,y:38},{id:'b07.ffn.mul',label:'Multiply',x:72,y:75},{id:'b07.ffn.down',label:'down_proj',x:92,y:75}];edges=[['b07.norm.output','b07.ffn.gate'],['b07.norm.output','b07.ffn.up'],['b07.ffn.gate','b07.ffn.silu'],['b07.ffn.silu','b07.ffn.mul'],['b07.ffn.up','b07.ffn.mul'],['b07.ffn.mul','b07.ffn.down']];
 }else if(module==='embedding'||module==='import'){
 defs=[{id:active,label:module==='embedding'?'Embedding table':'Raw tensor',x:50,y:75}];edges=[];
 }else if(!available.some(t=>t.id===active)){
 defs=[{id:active,label:'未采集',x:50,y:75}];edges=[];
 }else{
 defs=[{id:'b07.input',label:'Input',x:18,y:75},{id:'b07.norm.weight',label:'Weight',x:45,y:32},{id:'b07.norm.output',label:'RMSNorm → Y',x:76,y:75}];edges=[['b07.input','b07.norm.output'],['b07.norm.weight','b07.norm.output']];
 }
 nodes.innerHTML=defs.map((d,i)=>`<button class="flow-node ${d.id===operator||d.id===active?'selected':''}" data-node-index="${i}" style="left:${d.x}%;top:${d.y}px" title="${esc(d.id)}">${d.label}</button>`).join('');
 nodes.querySelectorAll<HTMLElement>('button').forEach((el,i)=>el.onclick=()=>select(isReal()||layer===7&&(module!=='attention'||head===5)||module==='embedding'||module==='import'?defs[i].id:`missing:Block ${layer} / ${defs[i].label}`));
 $('#flow-name').textContent=module==='lmhead'?'LM Head':module==='finalnorm'?'Final RMSNorm':module==='ffn'?'FFN':module==='attention'?'Attention':module==='embedding'?'Embedding':module==='import'?'Tensor view':'RMSNorm';$('#gqa').textContent=module==='attention'?`查询头 h=${head} → 共享 KV 头 g=${Math.floor(head/2)}`:isReal()?'实际前向 · 残差输入可在标签中检查':'合成观测 · 未载入模型';
 const render=()=>{const canvas=$<HTMLCanvasElement>('#flow-lines');canvas.width=flow.clientWidth;canvas.height=150;const ctx=canvas.getContext('2d')!;ctx.strokeStyle='#8991a7';ctx.fillStyle='#8991a7';ctx.lineWidth=1.2;for(const[from,to]of edges){const a=defs.find(d=>d.id===from)!,b=defs.find(d=>d.id===to)!;if(a===b)continue;const x1=a.x/100*canvas.width+35,y1=a.y,x2=b.x/100*canvas.width-35,y2=b.y;const mid=x1+(x2-x1)*.5;ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(mid,y1);ctx.lineTo(mid,y2);ctx.lineTo(x2,y2);ctx.stroke();ctx.beginPath();ctx.moveTo(x2,y2);ctx.lineTo(x2-5,y2-3);ctx.lineTo(x2-5,y2+3);ctx.closePath();ctx.fill();}};
 requestAnimationFrame(render);flowResize=render;
}
let flowResize=()=>{};new ResizeObserver(()=>flowResize()).observe($('#flow-inner'));

function renderTabs(meta:TensorMeta|null){
 const op=operator;let items:[string,string][]=[];
 if(isReal())items=realTabs(op,available);
 else if(/^b07\.[qkv]\.linear$/.test(op)||/^b07\.w[qkv]$/.test(op)){
  const l=op.startsWith('b07.w')?op.slice(-1):op.split('.')[1];items=[['Input','b07.norm.output'],['Weight','b07.w'+l],['Output',`b07.${l}.linear`]];
 }else if(/^b07\.[qk]\.norm$/.test(op)){
  const l=op.split('.')[1];items=[['Input',`b07.${l}.linear`],['Output',op]];
 }else if(/^b07\.[qk]\.rope$/.test(op)){
  const l=op.split('.')[1];items=[['Input',`b07.${l}.norm`],['Output',op]];
 }else if(op==='b07.scores')items=[['Input Q','b07.q.rope'],['Input K','b07.k.rope'],['Output',op]];
 else if(op==='b07.masked')items=[['Input','b07.scores'],['Output',op]];
 else if(op==='b07.p')items=[['Input (scores)','b07.masked'],['Output (P)',op]];
 else if(op==='b07.pv')items=[['Input P','b07.p'],['Input V','b07.v.linear'],['Output',op]];
 else if(op.startsWith('b07.ffn.')){
  const stage=op.split('.')[2];
  if(stage==='silu')items=[['Input','b07.ffn.gate'],['Output',op]];
  else if(stage==='mul')items=[['Input SiLU','b07.ffn.silu'],['Input Up','b07.ffn.up'],['Output',op]];
  else items=[['Input',stage==='down'?'b07.ffn.mul':'b07.norm.output'],['Weight',`b07.ffn.${stage}.weight`],['Output',`b07.ffn.${stage}`]];
 }else if(module==='norm'||op==='b07.norm.output')items=[['Input','b07.input'],['Weight','b07.norm.weight'],['Output','b07.norm.output']];
 else items=[['Raw tensor',op]];
 $('#tensor-tabs').innerHTML=items.map(([label,id])=>`<button data-tab="${id}" class="${active===id?'selected':''}">${label}</button>`).join('');
 $('#tensor-tabs').querySelectorAll<HTMLElement>('button').forEach(b=>b.onclick=()=>select(isReal()||meta?b.dataset.tab!:`missing:${b.textContent}`,true));
}
function select(id:string,fromTab=false){
 if(isReal()&&!fromTab){const match=/^b(\d+)(?:\.h(\d+))?/.exec(id);if(match){layer=Number(match[1]);if(match[2])head=Number(match[2]);module=id.includes('.ffn.')?'ffn':id.includes('.norm.')||id.includes('.postnorm.')?'norm':'attention';}else module=id.startsWith('embedding')?'embedding':id.startsWith('lm_head.')?'lmhead':id.startsWith('final.')?'finalnorm':id.startsWith('import.')?'import':'norm';}
 active=id;if(!fromTab)operator=isReal()?id:/^b07\.w[qkv]$/.test(id)?`b07.${id.slice(-1)}.linear`:id.startsWith('b07.ffn.')&&id.endsWith('.weight')?id.slice(0,-7):id;const meta=available.find(t=>t.id===id)||null;viewer.transpose=false;$('#transpose').classList.remove('selected');$('#transpose').setAttribute('aria-pressed','false');viewer.set(meta);
 $('#empty-state').hidden=!!meta;$('#empty-state').innerHTML=`${icon('database')}<h2>该张量尚未采集</h2><p>第一阶段仅提供 Block 07 / Head 05 的合成验证样例。<br>真实模型采集将在第二阶段接入，浏览操作不会触发推理。</p><button id="back-sample" class="primary">返回合成样例</button>`;if(!meta)$('#back-sample').onclick=()=>{layer=7;head=5;module='attention';select('b07.p');};
 if(!meta&&isReal()&&session.snapshot.mode==='preview'){$('#empty-state').innerHTML=`${icon('database')}<h2>当前为第1层预览</h2><p>项目附带Block 00全部头的权重和中间量。<br>导入完整Qwen3-0.6B后，可采集全部28层。</p><button id="open-model-import" class="primary">导入完整模型</button><button id="back-preview">返回Block 00</button>`;$('#open-model-import').onclick=modelDialog;$('#back-preview').onclick=()=>select('b00.h00.p');}
 else if(!meta&&isReal()){$('#empty-state').innerHTML=`${icon('database')}<h2>该张量尚未采集</h2><p>当前快照没有对应原始数据；浏览不会自动推理。</p><button id="fill-layer" class="primary">采集本层中间量</button>`;$('#fill-layer').onclick=()=>captureDialog(layer);}
 const notation=weightNotation(id,head);
 $('#matrix-title').innerHTML=notation?`${notation.html}<span class="weight-title-description">${notation.description}权重</span>`:esc(meta?meta.name:'未采集 · '+id.replace('missing:',''));
 $('#matrix-title').title=notation?`${notation.plain}；${notation.context}；实现键 ${notation.implementation}`:'';
 $('#matrix-subtitle').textContent=meta?`[${meta.shape.join(', ')}] · ${meta.dtype} · ${notation?notation.context+' · ':''}${meta.origin}`:'此处没有可查询的原始数值';
 $('#breadcrumb').textContent=meta?.scope==='import'||meta?.scope==='validation'?`验证 / 导入 › ${meta.name}`:module==='lmhead'?`LM Head › ${meta?.name||id}`:module==='finalnorm'?`Final RMSNorm › ${meta?.name||id}`:module==='embedding'?`Embedding › ${isReal()?'完整张量':'synthetic subset'}`:`Block ${String(layer).padStart(2,'0')}  ›  ${module==='attention'?'Attention  ›  Head '+String(head).padStart(2,'0'):module==='ffn'?'FFN':'RMSNorm'}  ›  ${meta?.name||'未采集'}`;
 if(notation)$('#breadcrumb').innerHTML=esc(`Block ${String(layer).padStart(2,'0')} › ${module==='ffn'?'FFN':'Attention'} › `)+notation.html;
 $('#inspect-shape').textContent=meta?`[${meta.shape.join(', ')}]`:'—';$('#inspect-dtype').textContent=meta?.dtype||'—';$('#inspect-source').textContent=meta?.origin||'未采集';$('#inspect-row').textContent='—';$('#inspect-col').textContent='—';$('#inspect-value').textContent='悬停以读取';$('#mask-state').textContent=meta?'选择图中的一个元素':'未采集';$('#row-axis').textContent=meta?.axes[0]?`(${meta.axes[0]})`:'';$('#col-axis').textContent=meta?.axes[1]?`(${meta.axes[1]})`:'';
 syncInspectorAxes();if(meta){autoRange=true;setAutoRange(meta);}
 renderTabs(meta);drawFlow();renderTree();
}
async function setAutoRange(meta:TensorMeta){
 const seq=++statsSequence,snapshot=session.snapshot.id;statsController?.abort();statsController=new AbortController();viewer.rangePending=true;viewer.distribution=null;$('#stats-method').textContent='全量统计中…';$('#stats-summary').textContent='首次按块扫描，完成后缓存复用；不会用采样极值作为自动端点。';$('#auto').classList.add('selected');$('#manual').classList.remove('selected');viewer.setStyle();
 try{const r=await fetch(`/api/statistics/${meta.id}?snapshot=${encodeURIComponent(snapshot)}`,{signal:statsController.signal});if(!r.ok)throw new Error((await r.json()).detail||'全量统计失败');const data:Statistics=await r.json();if(seq!==statsSequence||active!==meta.id||snapshot!==session.snapshot.id)return;
  viewer.distribution=data;viewer.rangePending=false;
  if(autoRange){viewer.options.min=data.color_min;viewer.options.max=data.color_max;viewer.options.linthresh=data.linthresh;viewer.options.palette=data.color_min<0?'diverging':'indigo';$<HTMLInputElement>('#min').value=String(data.color_min);$<HTMLInputElement>('#max').value=String(data.color_max);$<HTMLSelectElement>('#palette').value=viewer.options.palette;}
  $('#stats-method').textContent='全量极值';const fmt=(x:number|null)=>x===null?'—':formatValue(x);
  $('#stats-summary').textContent=`全量 min ${fmt(data.min)} · max ${fmt(data.max)}\n均值 ${fmt(data.mean)} · 总体方差 ${fmt(data.variance)}\n有效 ${data.count.toLocaleString()} / ${data.total.toLocaleString()}；排除 mask ${data.masked_count}、NaN/Inf ${data.nonfinite_count}${!data.count?'；无有效数值':data.absmax===0?'；全零张量，绘图范围±1':''}`;
  viewer.setStyle();updateBarLabels();
 }catch(e){if((e as Error).name==='AbortError'||seq!==statsSequence)return;$('#stats-method').textContent='统计失败';$('#stats-summary').textContent='无法取得全量范围；可选择手动色标查看。';toast(String(e));}
}
function syncInspectorAxes(){let axes=viewer.meta?.axes||[];if(axes.length===1)axes=['Row',axes[0]];if(viewer.transpose)axes=[axes[1],axes[0]];$('#row-axis').textContent=axes[0]?`(${axes[0]})`:'';$('#col-axis').textContent=axes[1]?`(${axes[1]})`:'';}
function updateBarLabels(){
 $('#color-max').textContent=String(viewer.options.max);$('#color-min').textContent=String(viewer.options.min);
 $('#colorbar-mode').textContent=viewer.options.scale==='log'?'Signed log':'Linear';
 $('#scale-explanation').textContent=(viewer.options.scale==='log'?`有符号 log1p，τ=${formatValue(threshold(viewer.options))}；零点可见，刻度为原始数值。`:'线性色标，刻度为原始数值。')+' 左侧为全量64箱频数，横向长度按 log(1+频数) 显示。';
 updateDisplayHelp();
}
function updateDisplayHelp(){
 $('#palette-help').textContent=paletteHelp(viewer.options.palette);
 $('#reducer-help').textContent=reducerHelp(viewer.reducer);
}
function toggleNav(){const off=$('.workspace').classList.toggle('nav-hidden');$('#toggle-nav').classList.toggle('active',!off);$('#toggle-nav').setAttribute('aria-pressed',String(!off));}
function toggleFlow(){const off=$('.workspace').classList.toggle('flow-hidden');$('#toggle-flow').classList.toggle('active',!off);$('#toggle-flow').setAttribute('aria-pressed',String(!off));}
$('#toggle-nav').onclick=$('#collapse-nav').onclick=toggleNav;$('#toggle-flow').onclick=$('#collapse-flow').onclick=toggleFlow;
$('#zoom-in').onclick=()=>viewer.zoom(1.5);$('#zoom-out').onclick=()=>viewer.zoom(1/1.5);$('#fit').onclick=()=>viewer.fit();$('#transpose').onclick=()=>{viewer.transpose=!viewer.transpose;$('#transpose').classList.toggle('selected',viewer.transpose);$('#transpose').setAttribute('aria-pressed',String(viewer.transpose));viewer.fit();viewer.setStyle();syncInspectorAxes();};
for(const mode of ['linear','log'] as const)$('#'+mode).onclick=()=>{viewer.options.scale=mode;$('#linear').classList.toggle('selected',mode==='linear');$('#log').classList.toggle('selected',mode==='log');viewer.setStyle();updateBarLabels();};
$('#auto').onclick=()=>{autoRange=true;if(viewer.meta)setAutoRange(viewer.meta);};$('#manual').onclick=()=>{autoRange=false;viewer.rangePending=false;viewer.setStyle();$('#manual').classList.add('selected');$('#auto').classList.remove('selected');$<HTMLInputElement>('#min').focus();};
for(const id of ['min','max'])$<HTMLInputElement>('#'+id).onchange=()=>{const min=Number($<HTMLInputElement>('#min').value),max=Number($<HTMLInputElement>('#max').value);if(!Number.isFinite(min)||!Number.isFinite(max)||max<=min){toast('色标范围需满足 Min < Max，且均为有限数值');return;}autoRange=false;$('#manual').classList.add('selected');$('#auto').classList.remove('selected');viewer.rangePending=false;viewer.options.min=min;viewer.options.max=max;viewer.setStyle();updateBarLabels();};
$<HTMLSelectElement>('#palette').onchange=e=>{viewer.options.palette=(e.target as HTMLSelectElement).value as 'indigo'|'diverging';viewer.setStyle();updateDisplayHelp();};$<HTMLSelectElement>('#reducer').onchange=e=>{viewer.reducer=(e.target as HTMLSelectElement).value;viewer.setStyle();updateDisplayHelp();};
async function updateStatus(){try{await fetch('/api/heartbeat',{method:'POST'});const s=await(await fetch('/api/status')).json();$('#resources').textContent=`服务 ${s.rss_mib} MiB · 图块缓存 ${s.cache_mib}/${s.cache_limit_mib} MiB · ${s.jobs?.[0]?.status==='running'?'独立采集进行中':'浏览服务不加载模型'}`;return s;}catch{return null;}}
$('#settings').onclick=async()=>{const s=await updateStatus();dialog('资源与本地存储',`<dl class="settings-data"><dt>查看服务RSS</dt><dd>${s?.rss_mib??'—'} MiB（不含浏览器）</dd><dt>系统盘可用空间</dt><dd>${s?.free_gib??'—'} GiB（项目所在磁盘）</dd><dt>图块命中 / 未命中</dt><dd>${s?.cache_hits??0} / ${s?.cache_misses??0}</dd><dt>数据位置</dt><dd>项目目录 / data</dd><dt>前端缓存预算</dt><dd>128 MiB · 最多2个在途图块请求</dd></dl><label class="field-label">服务图块缓存上限（MiB）<input type="number" id="cache-limit" min="16" max="512" value="${s?.cache_limit_mib??256}"></label><p class="small-note">这里只限制业务缓存，不是浏览器或操作系统总内存硬上限。当前无模型推理进程；磁盘LOD缓存将在后续实现。</p><div class="dialog-actions"><button id="clear-cache">清理图块缓存</button><button id="save-settings" class="primary">保存设置</button></div>`);
 $('#clear-cache').onclick=async()=>{await fetch('/api/cache/clear',{method:'POST'});viewer.clearCache();toast('已清理前后端内存图块缓存；原始数据保留');};$('#save-settings').onclick=async()=>{const r=await fetch('/api/settings',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({cache_mib:Number($<HTMLInputElement>('#cache-limit').value)})});if(!r.ok){toast('缓存额度需为16–512 MiB整数');return;}$<HTMLDialogElement>('#dialog').close();toast('资源设置已保存');updateStatus();};};
function download(blob:Blob,name:string){const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
$('#export').onclick=()=>{if(!viewer.meta){toast('请先选择已采集张量');return;}const v=currentViewport;dialog('导出当前张量',`<p><strong>${esc(weightNotation(viewer.meta.id,head)?.plain||viewer.meta.name)}</strong> · 导出保留原始存储dtype。</p><div class="range-inputs"><label>起始行<input id="export-row" type="number" value="${v.row}"></label><label>起始列<input id="export-col" type="number" value="${v.col}"></label></div><div class="range-inputs"><label>行数<input id="export-rows" type="number" value="${Math.min(32,v.rows)}"></label><label>列数<input id="export-cols" type="number" value="${Math.min(32,v.cols)}"></label></div><p class="small-note">单次最多1048576元素。BF16保存为uint16原始位型，附JSON说明；转置视图导出的轴顺序也会记录。</p><div class="dialog-actions"><button id="save-png">保存当前视图 PNG</button><button id="save-manifest">导出快照索引</button><button class="primary" id="save-npy">导出数值 NPY＋JSON</button></div>`);
 $('#save-png').onclick=()=>viewer.exportPng();$('#save-manifest').onclick=async()=>download(await(await fetch('/api/manifest?snapshot='+encodeURIComponent(session.snapshot.id))).blob(),'tensorscope-manifest.json');$('#save-npy').onclick=async()=>{const params=new URLSearchParams({snapshot:session.snapshot.id,row:$<HTMLInputElement>('#export-row').value,col:$<HTMLInputElement>('#export-col').value,rows:$<HTMLInputElement>('#export-rows').value,cols:$<HTMLInputElement>('#export-cols').value,transpose:String(viewer.transpose)});const r=await fetch(`/api/export/${viewer.meta!.id}?${params}`);if(!r.ok){toast((await r.json()).detail||'导出失败');return;}download(await r.blob(),viewer.meta!.id+'-slice.npy');download(new Blob([JSON.stringify({tensor:viewer.meta,selection:Object.fromEntries(params),original_shape:viewer.meta!.shape,transpose:viewer.transpose,encoding:viewer.meta!.dtype==='bfloat16'?'uint16-bf16-bits':viewer.meta!.dtype,source_snapshot:session.snapshot},null,2)],{type:'application/json'}),viewer.meta!.id+'-slice.json');};};
$('#import').onclick=()=>{dialog('导入本地 NPY',`<p>选择1D/2D数值数组。导入会将文件复制到本项目的 data/imports，之后使用内存映射分块读取，不整体加载到浏览器。</p><label class="field-label">存储编码<select id="import-encoding"><option value="native">原生dtype（FP32/FP16/整数等）</option><option value="bfloat16">BF16原始位型（uint16 NPY）</option></select></label><p class="small-note">首版单文件最多8GiB，不支持pickle或对象数组。三维及以上张量切片导入将在后续提供。</p><div class="dialog-actions"><button id="choose-npy" class="primary">${icon('folder-open')}选择文件</button></div><div id="import-progress" class="small-note"></div>`);$('#choose-npy').onclick=()=>$<HTMLInputElement>('#file-input').click();};
$<HTMLInputElement>('#file-input').onchange=async e=>{const f=(e.target as HTMLInputElement).files?.[0];if(!f)return;const encoding=$<HTMLSelectElement>('#import-encoding').value;$('#import-progress').textContent='正在复制和验证文件…';$<HTMLButtonElement>('#choose-npy').disabled=true;try{const r=await fetch(`/api/import?name=${encodeURIComponent(f.name)}&encoding=${encoding}`,{method:'POST',headers:{'Content-Type':'application/octet-stream'},body:f});if(!r.ok)throw new Error((await r.json()).detail||'导入失败');const t=await r.json();available.push(t);module='import';select(t.id);$<HTMLDialogElement>('#dialog').close();toast('已导入；统计范围为采样估计，可查询原始精确值');}catch(err){$('#import-progress').textContent=String(err);$<HTMLButtonElement>('#choose-npy').disabled=false;}finally{(e.target as HTMLInputElement).value='';}};
$('#exit').onclick=()=>{dialog('停止本地服务',`<p>停止后原始数据与设置保留。下次双击启动器即可重新打开。</p><div class="dialog-actions"><button class="primary" id="confirm-exit">停止并退出</button></div>`);$('#confirm-exit').onclick=async()=>{clearInterval(statusTimer);await fetch('/api/shutdown',{method:'POST'});$('#dialog-content').innerHTML='<h2>本地服务已停止</h2><p>可以关闭此页面。下次双击启动器重新打开。</p>';};};

async function loadSnapshot(id=''){
 const r=await fetch('/api/session'+(id?'?snapshot='+encodeURIComponent(id):''));if(!r.ok)throw new Error('快照加载失败');session=await r.json();available=session.tensors;viewer.clearCache();viewer.snapshot=session.snapshot.id;
 $('.sample-badge').textContent=isReal()?(session.snapshot.mode==='preview'?'真实Qwen3 · Block 00 预览':'真实Qwen3 · BF16 · 预采集'):'合成验证数据 · 非真实模型';$('.sidebar-note').textContent=isReal()?session.available_scope:'合成验证：仅Block 07 / Head 05';
 document.querySelector('footer>span:last-child')!.textContent='TensorScope · 离线查看 / 显式采集';
 const index=await(await fetch('/api/snapshots')).json();$<HTMLSelectElement>('#snapshot').innerHTML=index.items.map((s:{id:string,label:string})=>`<option value="${esc(s.id)}" ${s.id===session.snapshot.id?'selected':''}>${esc(s.label)}</option>`).join('');
 if(isReal()){layer=0;head=0;module='attention';active='b00.h00.p';}else{layer=7;head=5;module='attention';active='b07.p';}select(active);
}
async function showInput(){
 try{
  const response=await fetch('/api/input?snapshot='+encodeURIComponent(session.snapshot.id));if(!response.ok)throw new Error('无法读取输入记录');const data=await response.json();
  dialog('测试文本与 Token',`<p>WikiText-2 raw / test · ${data.tokens} tokens · 不加聊天模板</p><p class="small-note">数据版本 ${esc(data.dataset.revision)}<br>Token IDs SHA256：${esc(data.token_ids_sha256)}</p><textarea readonly class="input-preview">${esc(data.decoded_text)}</textarea><details id="token-details"><summary>Token ID 与分词结果</summary><label class="field-label">显示方式<select id="token-format"><option value="readable">可读文本（默认）</option><option value="raw">原始 tokenizer 表示</option><option value="bytes">UTF-8 字节</option></select></label><p class="small-note token-legend">␠ 表示空格，\\n 表示换行，\\t 表示制表符。原始 Ġ、Ċ 等是Qwen ByteLevel内部标记，并非原文字符。中文或emoji可能跨token分成UTF-8字节片段；片段显示十六进制，避免用U+FFFD替代字符冒充原文。完整文本见上方。</p><pre class="token-preview" id="token-lines"></pre></details><p class="small-note">这是固定演示输入，不是困惑度或量化质量评测结果。显示转换不会改变Token ID、原始分词记录或模型输入。</p>`);
  const render=()=>{$('#token-lines').textContent=tokenLines(data.input_ids,data.token_strings,$<HTMLSelectElement>('#token-format').value as 'readable'|'raw'|'bytes');};
  $<HTMLSelectElement>('#token-format').onchange=render;render();
 }catch(e){toast(String(e));}
}
async function modelDialog(){
 const response=await fetch('/api/model');const model=await response.json();
 dialog('Qwen3-0.6B 模型导入',`<p>当前预览包含第1层（Block 00）的权重及1024-token中间量。导入完整官方BF16模型后，可采集全部28层。</p><p class="small-note">模型：${esc(model.repo_id)}<br>固定版本：${esc(model.revision)}<br>状态：${model.ready?'完整模型已就绪':'等待导入或下载'} · ${model.capture_ready?'采集依赖已就绪':'请先安装采集依赖'}</p><label class="field-label">本地 Hugging Face 模型文件夹<input id="model-folder" type="text" placeholder="包含 config.json、model.safetensors 和 tokenizer 文件的目录"></label><div class="dialog-actions"><button id="pick-model-folder">选择文件夹</button><button id="import-model-folder" class="primary">校验并导入本地模型</button></div><p class="small-note">导入采用复制方式，校验版本、文件大小和SHA256，原文件夹保留。也可从固定官方版本在线下载，约1.42GiB。WikiText-2 test语料已附带。</p><div class="dialog-actions"><button id="download-model">下载官方模型</button><button id="install-capture-deps">安装采集依赖</button><button id="next-capture">新建采集</button><button id="model-jobs">查看任务</button></div><p id="model-error" class="small-note"></p>`);
 $('#pick-model-folder').onclick=async()=>{try{const r=await fetch('/api/model/pick-folder',{method:'POST'});const result=await r.json();if(!r.ok)throw new Error(result.detail);if(result.path)$<HTMLInputElement>('#model-folder').value=result.path;}catch(e){$('#model-error').textContent=String(e);}};
 const prepare=async(source:string)=>{if(!model.capture_ready){$('#model-error').textContent='请先点击“安装采集依赖”，安装完成后重新打开此窗口。';return;}try{const r=await fetch('/api/model/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source})});const result=await r.json();if(!r.ok)throw new Error(result.detail);await showJobs();}catch(e){$('#model-error').textContent=String(e);}};
 $('#import-model-folder').onclick=()=>{const path=$<HTMLInputElement>('#model-folder').value.trim();if(!path){$('#model-error').textContent='请选择模型文件夹。';return;}prepare(path);};
 $('#download-model').onclick=()=>prepare('');
 $('#install-capture-deps').onclick=async()=>{const r=await fetch('/api/runtime/capture',{method:'POST'});$('#model-error').textContent=(await r.json()).message;};
 $('#next-capture').onclick=()=>captureDialog();$('#model-jobs').onclick=showJobs;
}
$('#model-assets').onclick=modelDialog;

function captureDialog(fillLayer=-1){
 dialog(fillLayer>=0?`补充Block ${fillLayer}中间量`:'新建真实模型采集',`<p>Qwen3-0.6B · 官方BF16 · CPU · WikiText-2 raw test</p><label class="field-label">上下文 Token 数<input id="capture-tokens" type="number" min="16" max="2048" value="1024"></label><div class="choice"><label><input type="radio" name="capture-mode" value="full" ${fillLayer<0?'checked':''}>完整保存所有层、所有头</label><p>1024 tokens约9GiB快照；预留16GiB空间。后续浏览无需推理。</p></div><div class="choice"><label><input type="radio" name="capture-mode" value="checkpoint" ${fillLayer>=0?'checked':''}>检查点＋选层采集</label><p>保存全部权重与各层输入；只保存指定层的详细中间量。</p><label>详细采集层<input id="capture-layer" type="number" min="-1" max="27" value="${fillLayer}"></label><p class="small-note">-1仅保存检查点；0–27选择具体层。</p></div><p class="small-note">独立进程运行，不占用查看服务内存；复用已导入权重；尚未导入时下载固定官方版本。项目附带WikiText-2 test语料。原快照保留。${fillLayer>=0?'补算将读取当前快照的输入检查点，仅运行指定层，继承其余原始数据；上下文沿用原快照。':''}</p><div class="dialog-actions"><button id="start-real-capture" class="primary">开始采集</button><button id="show-jobs">查看任务</button></div><p id="capture-error" class="small-note"></p>`);
 if(fillLayer>=0){const tokens=$<HTMLInputElement>('#capture-tokens');tokens.value=String(session.snapshot.tokens||1024);tokens.disabled=true;(document.querySelector('input[name="capture-mode"][value="full"]') as HTMLInputElement).disabled=true;}
 $('#show-jobs').onclick=showJobs;
 $('#start-real-capture').onclick=async()=>{const mode=(document.querySelector('input[name="capture-mode"]:checked') as HTMLInputElement).value;const r=await fetch('/api/jobs',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({mode,tokens:Number($<HTMLInputElement>('#capture-tokens').value),layer:Number($<HTMLInputElement>('#capture-layer').value),replay:fillLayer>=0?session.snapshot.id:''})});if(!r.ok){$('#capture-error').textContent=(await r.json()).detail;return;}showJobs();};
}
let jobsTimer=0;
async function showJobs(){
 clearTimeout(jobsTimer);const jobs=await(await fetch('/api/jobs')).json();dialog('采集任务',`<div id="jobs-content"></div>`);
 const render=(list:any[])=>{const holder=$('#jobs-content');if(!holder)return;holder.innerHTML=list.length?list.map(j=>`<div class="choice"><strong>${esc(j.id)}</strong><p>${esc(j.status)} · ${esc(j.message)}</p><p class="small-note">${j.elapsed_s??0}s · 峰值进程内存 ${j.peak_rss_mib??'—'} MiB</p>${j.status==='running'?`<button data-cancel="${esc(j.id)}">请求取消</button>`:j.status==='complete'?(j.snapshot?`<button data-load="${esc(j.snapshot)}" class="primary">打开快照</button>`:`<button data-capture class="primary">新建采集</button>`):''}</div>`).join(''):'尚无任务';holder.querySelectorAll<HTMLElement>('[data-capture]').forEach(el=>el.onclick=()=>captureDialog());holder.querySelectorAll<HTMLElement>('[data-cancel]').forEach(el=>el.onclick=async()=>{await fetch(`/api/jobs/${el.dataset.cancel}/cancel`,{method:'POST'});toast('已请求取消，等待当前算子或文件完成');});holder.querySelectorAll<HTMLElement>('[data-load]').forEach(el=>el.onclick=async()=>{await loadSnapshot(el.dataset.load);$<HTMLDialogElement>('#dialog').close();});};
 render(jobs);const poll=async()=>{if(!$<HTMLDialogElement>('#dialog').open||!$('#jobs-content'))return;try{render(await(await fetch('/api/jobs')).json());}finally{jobsTimer=window.setTimeout(poll,2000);}};jobsTimer=window.setTimeout(poll,2000);
}
async function boot(){try{await loadSnapshot();await updateStatus();statusTimer=window.setInterval(updateStatus,6000);}catch(e){$('#matrix-title').textContent='无法连接本地服务';$('#matrix-subtitle').textContent='请重新双击启动器；运行日志位于项目 logs 目录。';toast(String(e));}}
$<HTMLSelectElement>('#snapshot').onchange=async e=>{try{await loadSnapshot((e.target as HTMLSelectElement).value);}catch(err){toast(String(err));}};
$('#capture').onclick=()=>captureDialog();
$('#help').onclick=()=>{dialog('使用帮助',`<ol class="help-list"><li>默认打开Qwen3-0.6B第1层（Block 00）真实BF16预览。通过“模型导入”准备完整权重，再点“新建采集”查看全部28层。</li><li>左侧选择Block和查询头；h对应Q头，g为共享KV头，编号从0开始。所有块的完整权重、归一化和FFN均可展开。</li><li>顶部可切换全模型、Transformer块、Attention、FFN和当前算子框图；路径高亮当前张量所在位置，点击节点逐层进入。架构总览同时展示模型、块与模块结构；框图切层只读元数据，不启动推理。节点点击可选择对应张量，下面标签切换输入、权重、输出。模型投影权重按[out_features,in_features]存储，线性计算为XWᵀ。</li><li>滚轮缩放、拖动平移；标量气泡显示原始值和坐标，标尺紧贴数据边缘，主刻度参考线与单元格对齐；悬停标尺可高亮并查整行/整列统计。放大后可见逐元素小刻度，单元格不足1像素时需放大以精确定位。自动色标使用全量极值，权重和有符号张量采用±max(abs)。全零张量使用±1绘图。统计排除causal mask和NaN/Inf，方差为总体方差(ddof=0)。目录展开状态在选择张量时保留。色标与LOD聚合不改变原始数据。BF16数据保留原始16位位型；FP32内部量保持FP32。</li><li>左、右侧栏可拖动分隔条调整宽度；导航和流程图独立收起。小窗口可横向滚动。</li><li>“测试文本与Token”查看标准test输入、分词、数据版本和哈希；这是演示，不是精度评测。</li><li>“新建采集”可完整保存或保存检查点和选层中间量。任务窗口可查看进度、取消、打开完成的快照；只有显式采集才运行模型。</li><li>导出保留原始dtype及来源元数据；资源设置清理图块缓存不会删除原始快照。</li></ol><button id="help-jobs">查看采集任务</button>`);const b=$('#help-jobs');if(b)b.onclick=showJobs;};
boot();
