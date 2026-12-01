import type {TensorMeta} from './viewer';
export type Level='model'|'block'|'attention'|'ffn'|'detail';
export type Structure={model?:string,blocks:number,q_heads?:number,kv_heads?:number,head_dim?:number};
export type Location={region:'block'|'embedding'|'finalnorm'|'lmhead'|'input'|'external',layer?:number,head?:number,module:string};
export type Context={structure:Structure,tensors:TensorMeta[],active:string,operator:string,layer:number,head:number,module:string};
export type GraphNode={id:string,label:string,target?:string,level?:Level,x:number,y:number,width?:number,caption?:string,location?:boolean};
export type GraphEdge={from:string,to:string,residual?:boolean,via?:number};
export type Graph={title:string,note:string,width:number,height:number,nodes:GraphNode[],edges:GraphEdge[]};
export function locateTensor(id:string):Location{
 const b=/^b(\d+)(?:\.h(\d+))?\.(.*)$/.exec(id);
 if(b){const tail=b[3];return {region:'block',layer:Number(b[1]),head:b[2]===undefined?undefined:Number(b[2]),module:tail.startsWith('ffn.')?'FFN':tail.startsWith('postnorm.')?'Post-attention RMSNorm':tail.startsWith('norm.')?'Input RMSNorm':tail==='input'?'块输入':tail==='output'?'块输出':tail.startsWith('attention.residual')?'Attention 残差':'Attention'};}
 if(id.startsWith('embedding.'))return {region:'embedding',module:'Embedding'};
 if(id.startsWith('final.'))return {region:'finalnorm',module:'Final RMSNorm'};
 if(id.startsWith('lm_head.'))return {region:'lmhead',module:'LM Head'};
 if(id.startsWith('input.')||id.startsWith('position.')||id.startsWith('rope.'))return {region:'input',module:'输入 / 位置编码'};
 return {region:'external',module:'导入 / 验证数据'};
}
export function locationText(c:Context){
 const l=locateTensor(c.active),parts=[c.structure.model||'Qwen3-0.6B'];
 if(l.region==='block'){parts.push(`Block ${String(l.layer).padStart(2,'0')}`,l.module);if(l.head!==undefined)parts.push(`h=${l.head} / g=${Math.floor(l.head/((c.structure.q_heads||16)/(c.structure.kv_heads||8)))}`);}
 else parts.push(l.module);
 parts.push(c.active);return parts.join(' › ');
}
export function canonicalOperator(id:string,head:number){
 let m=/^(b\d+\.h\d+)\.w([qkv])$/.exec(id);if(m)return m[1]+'.'+m[2]+'.linear';
 m=/^(b\d+\.attn)\.([qkvo])\.(?:weight|input|output)$/.exec(id);if(m)return m[2]==='o'?m[1]+'.o.output':m[1].split('.')[0]+`.h${String(head).padStart(2,'0')}.${m[2]}.linear`;
 m=/^(b\d+)\.attn\.([qk])_norm\./.exec(id);if(m)return m[1]+`.h${String(head).padStart(2,'0')}.${m[2]}.norm`;
 if(/^b\d+\.ffn\.(gate|up|down)\.weight$/.test(id))return id.slice(0,-7);
 if(/\.(?:norm|postnorm)\.weight$/.test(id))return id.slice(0,-7)+'.output';
 if(id==='lm_head.weight')return 'lm_head.output';if(id==='embedding.weight')return 'embedding.output';
 return id;
}
export function buildGraph(level:Level,c:Context):Graph{
 const b=`b${String(c.layer).padStart(2,'0')}`,h=b+`.h${String(c.head).padStart(2,'0')}`,loc=locateTensor(c.active);
 const nodes:GraphNode[]=[],edges:GraphEdge[]=[];let title='',note='',height=170;
 const node=(id:string,label:string,x:number,y:number,target?:string,next?:Level,width=96,caption?:string)=>{nodes.push({id,label,x,y,target,level:next,width,caption});};
 const edge=(from:string,to:string,residual=false,via?:number)=>edges.push({from,to,residual,via});
 if(level==='model'){
  title='全模型架构';height=Math.max(225,Math.ceil(c.structure.blocks/7)*42+60);
  note=`${c.structure.blocks} 个Decoder Block按箭头蛇形排列；点击块进入内部，紫色框标出当前张量所在阶段。`;
  node('input','Token IDs',55,100,'input.ids','detail',84);node('embedding','Embedding',170,100,'embedding.output','detail',100);edge('input','embedding');
  for(let i=0;i<c.structure.blocks;i++){
   const row=Math.floor(i/7),col=row%2?6-i%7:i%7,id=`model.b${i}`;
   node(id,`Block ${String(i).padStart(2,'0')}`,300+col*80,30+row*42,`b${String(i).padStart(2,'0')}.input`,'block',70);
   nodes.at(-1)!.location=loc.region==='block'&&loc.layer===i;
   edge(i?'model.b'+(i-1):'embedding',id);
  }
  node('final','Final RMSNorm',910,74,'final.norm.output','detail',112);node('lm','LM Head',1030,130,'lm_head.output','detail',90);
  edge('model.b'+(c.structure.blocks-1),'final',false,height-18);edge('final','lm');
  for(const n of nodes)if((n.id==='embedding'&&loc.region==='embedding')||(n.id==='final'&&loc.region==='finalnorm')||(n.id==='lm'&&loc.region==='lmhead')||(n.id==='input'&&loc.region==='input'))n.location=true;
 }else if(level==='block'){
  title=`Block ${c.layer} · Pre-norm Decoder`;height=160;
  note='实线为主计算流，虚线为残差旁路；Attention后和FFN后分别与残差相加。';
  node('x','块输入 X',55,75,b+'.input');node('n1','RMSNorm',185,75,b+'.norm.output');
  node('attn','GQA Attention',340,75,b+'.attn.o.output','attention',128);
  node('add1','＋ Residual',495,75,b+'.attention.residual');node('n2','RMSNorm',640,75,b+'.postnorm.output');
  node('ffn','SwiGLU FFN',790,75,b+'.ffn.down','ffn',118);node('add2','＋ Residual',975,75,b+'.output',undefined,118);
  ['x','n1','attn','add1','n2','ffn','add2'].slice(1).forEach((id,i)=>edge(['x','n1','attn','add1','n2','ffn'][i],id));
  edge('x','add1',true,25);edge('add1','add2',true,128);
  for(const n of nodes)n.location=loc.region==='block'&&loc.layer===c.layer&&((n.id==='ffn'&&loc.module==='FFN')||(n.id==='attn'&&loc.module==='Attention')||(n.id==='n1'&&loc.module==='Input RMSNorm')||(n.id==='n2'&&loc.module==='Post-attention RMSNorm')||n.target===c.active);
 }else{
  let family=level;
  if(level==='detail'){const owner=locateTensor(c.operator);family=owner.module==='FFN'?'ffn':owner.module==='Attention'?'attention':'detail';}
  if(family==='attention'){
   title=`Block ${c.layer} · Attention · h=${c.head} / g=${Math.floor(c.head/((c.structure.q_heads||16)/(c.structure.kv_heads||8)))}`;height=195;
   note=`${c.structure.q_heads||16} Q头 / ${c.structure.kv_heads||8} KV头，head_dim=${c.structure.head_dim||128}；图中展示选定查询头，所有头的PV拼接后才进入W_o。`;
   node('x','RMSNorm → X',65,90,b+'.norm.output',undefined,118);
   for(const [role,y] of [['q',35],['k',90],['v',150]] as const)node(role,role.toUpperCase()+' proj',220,y,h+'.'+role+'.linear');
   node('qn','Q Norm',355,35,h+'.q.norm');node('kn','K Norm',355,90,h+'.k.norm');
   node('qr','RoPE Q',480,35,h+'.q.rope');node('kr','RoPE K',480,90,h+'.k.rope');node('score','QKᵀ / √d',620,60,h+'.scores');
   node('mask','Causal Mask',750,60,h+'.masked');node('p','Softmax P',900,60,h+'.p');
   node('pv','PV (该头)',690,150,h+'.pv');node('concat','Concat 全部头',845,150,b+'.attn.o.input',undefined,122);node('o','O proj',1010,150,b+'.attn.o.output');
   for(const pair of [['x','q'],['x','k'],['x','v'],['q','qn'],['k','kn'],['qn','qr'],['kn','kr'],['qr','score'],['kr','score'],['score','mask'],['mask','p'],['v','pv'],['pv','concat'],['concat','o']])edge(pair[0],pair[1]);edge('p','pv',false,106);
  }else if(family==='ffn'){
   title=`Block ${c.layer} · SwiGLU FFN`;note='gate与up为并行投影；SiLU(gate) ⊙ up经过down投影，再与Attention后的残差流相加。';height=205;
   node('x','Post RMSNorm',75,85,b+'.postnorm.output',undefined,124);node('gate','Gate proj',290,35,b+'.ffn.gate');node('up','Up proj',290,140,b+'.ffn.up');node('silu','SiLU',480,35,b+'.ffn.silu');node('mul','⊙ Multiply',650,85,b+'.ffn.mul');node('down','Down proj',825,85,b+'.ffn.down');node('out','＋ Residual',1005,85,b+'.output');
   for(const pair of [['x','gate'],['x','up'],['gate','silu'],['silu','mul'],['up','mul'],['mul','down'],['down','out']])edge(pair[0],pair[1]);
   node('res','残差流',75,150,b+'.attention.residual');edge('res','x');edge('res','out',true,185);
  }else if(loc.region==='embedding'){
   title='Embedding · 查表';note='Token ID查表得到隐藏向量，Embedding权重与LM Head权重共享。';
   node('ids','Token IDs',150,95,'input.ids');node('weight','Embedding表',500,35,'embedding.weight',undefined,126);node('lookup','Embedding输出',840,95,'embedding.output',undefined,140);edge('ids','lookup');edge('weight','lookup');
  }else if(loc.region==='lmhead'){
   title='LM Head · 输出投影';note='Y = X Wᵀ；W与Embedding表共享。输出为全部输入Token位置的词表logits。';
   node('x','隐藏向量 X',150,95,'lm_head.input',undefined,120);node('w','共享权重 W',500,35,'lm_head.weight',undefined,126);node('y','Logits',850,95,'lm_head.output');edge('x','y');edge('w','y');
  }else if(loc.region==='finalnorm'||loc.region==='block'&&loc.module.includes('RMSNorm')){
   const root=loc.region==='finalnorm'?'final.norm':loc.module.startsWith('Post')?b+'.postnorm':b+'.norm';
   title=loc.region==='finalnorm'?'Final RMSNorm':loc.module;note='方差、逆RMS、normalized保留实际FP32中间量；输出保持实际前向dtype。';
   node('x','Input',75,90,root+'.input');node('v','Variance FP32',270,90,root+'.variance',undefined,135);node('r','Inverse RMS',465,90,root+'.inv_rms',undefined,128);node('n','Normalized FP32',690,90,root+'.normalized_fp32',undefined,148);node('w','Norm weight',895,30,root+'.weight');node('y','Output',1015,90,root+'.output');
   for(const pair of [['x','v'],['v','r'],['r','n'],['x','n'],['n','y'],['w','y']])edge(pair[0],pair[1]);
  }else{
   title=loc.module;note=loc.region==='external'?'该张量没有模型结构归属，不将其映射到虚构的Transformer算子。':'当前为输入或块边界张量；切换模型/块级框图查看上下游位置。';node('raw',c.active,540,80,c.active,undefined,260);
  }
 }
 return {title,note,width:1080,height,nodes,edges};
}
