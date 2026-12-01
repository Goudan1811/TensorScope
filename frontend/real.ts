import type {TensorMeta} from './viewer';
import {weightNotation} from './notation';
const esc=(s:string)=>s.replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]!));
export function realTree(tensors:TensorMeta[],layer:number,head:number,active:string,blocks:number,heads:number){
 const leaf=(t:TensorMeta)=>{const n=weightNotation(t.id,head);return `<button class="tree-leaf ${t.id===active?'selected':''}" data-real-id="${t.id}" title="${esc(t.id)}"><i class="ph ph-squares-four"></i><span class="tree-leaf-label">${n?n.html:esc(t.name.replace(/^b\d+\.(?:h\d+\.)?/,''))}</span></button>`;};
 const group=(name:string,items:TensorMeta[],open=false)=>items.length?`<details ${open?'open':''}><summary><i class="ph ph-caret-right"></i>${name} (${items.length})</summary>${items.map(leaf).join('')}</details>`:'';
 const bprefix=`b${String(layer).padStart(2,'0')}`,hp=bprefix+`.h${String(head).padStart(2,'0')}.`;
 const rows=Array.from({length:blocks},(_,b)=>{const base=`b${String(b).padStart(2,'0')}`;const present=tensors.some(t=>t.id.startsWith(base+'.'));if(b!==layer)return `<button class="tree-leaf" data-real-layer="${b}"><i class="ph ph-cube"></i>Block ${String(b).padStart(2,'0')}${present?'':' · 未采集'}</button>`;
 const all=tensors.filter(t=>t.id.startsWith(base+'.')&&!/\.h\d+\./.test(t.id)),by=(p:string)=>all.filter(t=>p==='weights'?t.kind==='weight':t.kind!=='weight'&&t.id.startsWith(base+'.'+p));
 return `<details open class="block"><summary><i class="ph ph-cube"></i>Block ${String(b).padStart(2,'0')}</summary><div class="block-children"><details open><summary>Attention · 按头观察</summary><label class="head-select">查询头<select id="real-head">${Array.from({length:heads},(_,h)=>`<option value="${h}" ${h===head?'selected':''}>h = ${h} → g = ${Math.floor(h/2)}</option>`).join('')}</select></label>${group('权重',tensors.filter(t=>t.id.startsWith(hp)&&t.kind==='weight'),true)}${group('激活',tensors.filter(t=>t.id.startsWith(hp)&&t.kind!=='weight'),true)}</details>${group('完整 Attention / Norm 权重',by('weights').filter(t=>!t.id.includes('.ffn.')))}${group('FFN 权重',by('weights').filter(t=>t.id.includes('.ffn.')),true)}${group('FFN 激活',by('ffn'),true)}${group('Input RMSNorm',by('norm'))}${group('Post-attention RMSNorm',by('postnorm'))}${group('Attention 完整投影 / QK Norm',by('attn'))}${group('残差和块边界',all.filter(t=>t.kind!=='weight'&&/\.(input|output|attention\.residual)$/.test(t.id)&&!t.id.includes('.attn.')&&!t.id.includes('.ffn.')&&!t.id.includes('.norm.')&&!t.id.includes('.postnorm.')))}</div></details>`;}).join('');
 return `<div class="tree-root"><strong>Qwen3-0.6B · 真实快照</strong></div><button class="tree-leaf" id="view-input"><i class="ph ph-text-align-left"></i>测试文本与Token</button>${group('Embedding',tensors.filter(t=>t.id.startsWith('embedding.')),true)}<details open><summary>Transformer Blocks (${blocks})</summary>${rows}</details>${group('Final RMSNorm',tensors.filter(t=>t.id.startsWith('final.')))}${group('LM Head',tensors.filter(t=>t.id.startsWith('lm_head.')))}${group('位置 / RoPE / Mask',tensors.filter(t=>t.id.startsWith('position.')||t.id.startsWith('rope.')||t.id.startsWith('attention.mask')))}${group('输入 / 导入',tensors.filter(t=>t.id.startsWith('input.')||t.scope==='import'))}`;
}
export function realTabs(op:string,tensors:TensorMeta[]):[string,string][]{
 const meta=tensors.find(t=>t.id===op);if(!meta)return [['未采集',op]];
 const items=Object.entries(meta.inputs||{}).filter(([,v])=>!!v) as [string,string][];
 const wh=/^(b\d+\.h\d+)\.w([qkv])$/.exec(op),wf=/^(b\d+\.ffn\.(gate|up|down))\.weight$/.exec(op),wa=/^(b\d+\.attn\.[qkvo])\.weight$/.exec(op);
 if(wh){const base=wh[1].split('.')[0];return [['Input',base+'.norm.output'],['Weight',op],['Output',wh[1]+'.'+wh[2]+'.linear']];}
 if(wf)return [['Input',wf[1]+'.input'],['Weight',op],['Output',wf[1]]];
 if(wa)return [['Input',wa[1]+'.input'],['Weight',op],['Output',wa[1]+'.output']];
 return [...items,['Output / 原始张量',op]];
}
export function realFlow(layer:number,head:number,module:string,active:string){
 const b=`b${String(layer).padStart(2,'0')}`,h=b+`.h${String(head).padStart(2,'0')}`;
 type Node={id:string,label:string,x:number,y:number};let nodes:Node[],edges:[string,string][]=[];
 const node=(suffix:string,label:string,x:number,y:number,root=b)=>({id:root+'.'+suffix,label,x,y});
 if(module==='attention'){
  nodes=[node('norm.output','RMSNorm',5,75),node('q.linear','Q proj',18,26,h),node('k.linear','K proj',18,75,h),node('v.linear','V proj',18,124,h),node('q.norm','Q Norm',31,26,h),node('k.norm','K Norm',31,75,h),node('q.rope','RoPE Q',44,26,h),node('k.rope','RoPE K',44,75,h),node('scores','QKᵀ / √d',57,50,h),node('masked','Mask',68,50,h),node('p','Softmax P',80,50,h),node('pv','PV',80,124,h),node('attn.o.output','O proj',93,124),node('attention.residual','Residual',93,26)];
  edges=[[b+'.norm.output',h+'.q.linear'],[b+'.norm.output',h+'.k.linear'],[b+'.norm.output',h+'.v.linear'],[h+'.q.linear',h+'.q.norm'],[h+'.k.linear',h+'.k.norm'],[h+'.q.norm',h+'.q.rope'],[h+'.k.norm',h+'.k.rope'],[h+'.q.rope',h+'.scores'],[h+'.k.rope',h+'.scores'],[h+'.scores',h+'.masked'],[h+'.masked',h+'.p'],[h+'.p',h+'.pv'],[h+'.v.linear',h+'.pv'],[h+'.pv',b+'.attn.o.output'],[b+'.attn.o.output',b+'.attention.residual']];
 }else if(module==='ffn'){
  nodes=[node('postnorm.output','RMSNorm',7,75),node('ffn.gate','Gate',27,32),node('ffn.up','Up',27,118),node('ffn.silu','SiLU',46,32),node('ffn.mul','Multiply',64,75),node('ffn.down','Down',80,75),node('output','Residual',94,75)];
  edges=[[b+'.postnorm.output',b+'.ffn.gate'],[b+'.postnorm.output',b+'.ffn.up'],[b+'.ffn.gate',b+'.ffn.silu'],[b+'.ffn.silu',b+'.ffn.mul'],[b+'.ffn.up',b+'.ffn.mul'],[b+'.ffn.mul',b+'.ffn.down'],[b+'.ffn.down',b+'.output']];
 }else{nodes=[{id:active,label:active,x:50,y:75}];}
 return {nodes,edges};
}
