// Code-level pointer/keyboard contracts; not browser rendering QA.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
const {default:ts}=await import(process.env.TENSORSCOPE_TEST_TYPESCRIPT || 'typescript');

async function loadTS(file){
 const source=await fs.readFile(new URL('../frontend/'+file,import.meta.url),'utf8');
 let js=ts.transpileModule(source,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
 if(file==='real.ts'||file==='axes.ts'){
  const dependency=file==='real.ts'?'notation':'plot-geometry';
  const dep=await fs.readFile(new URL('../frontend/'+dependency+'.ts',import.meta.url),'utf8');
  const compiled=ts.transpileModule(dep,{compilerOptions:{target:ts.ScriptTarget.ES2022,module:ts.ModuleKind.ESNext}}).outputText;
  js=js.replace("'./"+dependency+"'",JSON.stringify('data:text/javascript;base64,'+Buffer.from(compiled).toString('base64')));
 }
 return import('data:text/javascript;base64,'+Buffer.from(js).toString('base64'));
}
const {setupResizablePanels}=await loadTS('panels.ts');
const {weightNotation}=await loadTS('notation.ts');
const {realFlow,realTabs,realTree}=await loadTS('real.ts');
const {color,colorTicks,valueAt,fraction}=await loadTS('color.ts');
const {hoverTarget,axisTicks,visibleMatrix,minorTicks}=await loadTS('plot-geometry.ts');
const {drawAxes}=await loadTS('axes.ts');
const {paletteHelp,reducerHelp}=await loadTS('display-help.ts');
const {TreeState}=await loadTS('tree-state.ts');
const {AxisQueries}=await loadTS('tooltip.ts');
const {tokenBytes,describeToken,tokenLines,visibleTokenText}=await loadTS('token-display.ts');
const {buildGraph,locateTensor,canonicalOperator,locationText}=await loadTS('architecture.ts');
const pause=()=>new Promise(r=>setTimeout(r,210));

const architectureContext=(active='b27.h15.p',operator=active)=>({structure:{model:'Qwen3-0.6B',blocks:28,q_heads:16,kv_heads:8,head_dim:128},active,operator,layer:27,head:15,module:'attention',tensors:[]});
test('model architecture contains every block in order and locates the active tensor',()=>{
 const c=architectureContext(),g=buildGraph('model',c),blocks=g.nodes.filter(n=>n.id.startsWith('model.b'));
 assert.equal(blocks.length,28);assert.equal(blocks.find(n=>n.location).target,'b27.input');
 for(let i=1;i<28;i++)assert.ok(g.edges.some(e=>e.from===`model.b${i-1}`&&e.to===`model.b${i}`));
 assert.match(locationText(c),/Block 27 › Attention › h=15 \/ g=7/);
 assert.equal(locateTensor('b02.ffn.down.weight').module,'FFN');
 for(const [id,region]of [['embedding.weight','embedding'],['final.norm.output','finalnorm'],['lm_head.output','lmhead'],['import.a','external']])assert.equal(locateTensor(id).region,region);
});
test('block and module architectures preserve both residuals and all-head concatenation',()=>{
 const c=architectureContext(),block=buildGraph('block',c);
 assert.deepEqual(block.edges.filter(e=>e.residual).map(e=>[e.from,e.to]),[['x','add1'],['add1','add2']]);
 const a=buildGraph('attention',c);assert.ok(a.edges.some(e=>e.from==='pv'&&e.to==='concat'));assert.ok(a.edges.some(e=>e.from==='concat'&&e.to==='o'));assert.ok(!a.edges.some(e=>e.from==='pv'&&e.to==='o'));
 const f=buildGraph('ffn',c);assert.ok(f.edges.some(e=>e.from==='x'&&e.to==='up'));assert.ok(!f.edges.some(e=>e.from==='gate'&&e.to==='up'));assert.ok(f.edges.some(e=>e.residual&&e.from==='res'&&e.to==='out'));
});
test('detail view preserves operator context and resolves weight projections',()=>{
 assert.match(buildGraph('detail',architectureContext('b27.postnorm.output','b27.ffn.gate')).title,/SwiGLU FFN/);
 assert.match(buildGraph('detail',architectureContext('b27.input')).title,/块输入/);
 assert.match(buildGraph('detail',architectureContext('lm_head.weight')).title,/LM Head/);
 assert.equal(canonicalOperator('b27.h15.wk',15),'b27.h15.k.linear');
 assert.equal(canonicalOperator('b27.ffn.gate.weight',15),'b27.ffn.gate');
 const cfg=architectureContext();cfg.structure.blocks=4;assert.equal(buildGraph('model',cfg).nodes.filter(n=>n.id.startsWith('model.b')).length,4);
});

test('Qwen byte-level whitespace becomes readable without changing IDs',()=>{
 assert.equal(describeToken('ĊĊ').readable,'\\n\\n');
 assert.equal(describeToken('ĠRobert').readable,'␠Robert');
 assert.equal(describeToken('Ġ=').readable,'␠=');
 assert.deepEqual(tokenBytes('ĊĠ'),[10,32]);
 assert.match(tokenLines([8397],['ĠRobert']),/8397  ␠Robert/);
 assert.match(tokenLines([8397],['ĠRobert'],'raw'),/ĠRobert/);
 assert.match(tokenLines([8397],['ĠRobert'],'bytes'),/20 52 6F 62 65 72 74/);
 assert.equal(visibleTokenText('\\n'),'\\\\n');
});

test('UTF-8 fragments and special tokens are preserved instead of replacement glyphs',()=>{
 // 0xE4 0xBD / 0xA0 split the UTF-8 encoding of 你 across two tokens.
 const a=describeToken('ä½'),b=describeToken('ł');
 assert.equal(a.fragment,true);assert.match(a.readable,/E4 BD/);assert.equal(b.fragment,true);assert.match(b.readable,/A0/);
 assert.equal(new TextDecoder('utf-8',{fatal:true}).decode(new Uint8Array([...tokenBytes('ä½'),...tokenBytes('ł')])),'你');
 assert.equal(describeToken('<|im_start|>').readable,'<|im_start|>');
 assert.doesNotMatch(a.readable+b.readable,/\uFFFD/);
});

test('ByteLevel bytes match the pinned official tokenizer for multilingual input',async()=>{
 const fixture=JSON.parse(await fs.readFile(new URL('fixtures/qwen-bytelevel.json',import.meta.url),'utf8'));
 assert.equal(fixture.decoder.type,'ByteLevel');
 for(const example of fixture.cases){
  const bytes=example.raw.flatMap(raw=>tokenBytes(raw));
  assert.equal(new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(new Uint8Array(bytes)),example.decoded);
  for(const raw of example.raw){const item=describeToken(raw);if(item.fragment)assert.match(item.readable,/UTF-8 字节片段/);}
 }
});

test('linear and signed-log colorbar invert the mapping and label zero',()=>{
 for(const scale of ['linear','log']){
  const o={min:-193,max:193,scale,palette:'diverging'};
  for(const t of [0,.01,.25,.5,.75,.99,1])assert.ok(Math.abs(fraction(valueAt(t,o),o)-t)<1e-12);
  const ticks=colorTicks(o,400);assert.equal(ticks[0],-193);assert.equal(ticks.at(-1),193);assert.ok(ticks.includes(0));
  assert.deepEqual(color(valueAt(.5,o),o),[242,245,250]);
  if(scale==='log')assert.ok(colorTicks(o,120).some(v=>v!==0&&Math.abs(v)<193));
 }
});

test('dimension ticks do not overlap for thin tensors and zoom changes density',()=>{
 assert.ok(axisTicks(0,1024,.01,28).length<=1);
 assert.ok(axisTicks(840,875,16,28).length>axisTicks(840,875,1,28).length);
 assert.deepEqual(hoverTarget(30,90,400,300,60,30,10,10,20,30),{kind:'row',index:6});
 assert.deepEqual(hoverTarget(95,250,400,300,60,30,10,10,20,30),{kind:'column',index:3});
 assert.deepEqual(hoverTarget(95,90,400,300,60,30,10,10,20,30),{kind:'scalar',row:6,col:3});
 assert.equal(hoverTarget(390,280,400,300,60,30,10,10,20,30),null);
});

test('rulers attach to the actual mapping and hit tests follow panning',()=>{
 assert.deepEqual(visibleMatrix(800,600,200,40,2,2,100,200),{left:200,right:600,top:40,bottom:240});
 assert.deepEqual(hoverTarget(185,61,800,600,200,40,2,2,100,200),{kind:'row',index:10});
 assert.deepEqual(hoverTarget(221,255,800,600,200,40,2,2,100,200),{kind:'column',index:10});
 assert.equal(hoverTarget(20,61,800,600,200,40,2,2,100,200),null);
 assert.equal(hoverTarget(221,590,800,600,200,40,2,2,100,200),null);
 assert.deepEqual(minorTicks(0,4,5),[0,1,2,3]);assert.deepEqual(minorTicks(0,1000,.1),[]);
});

test('drawn grid, ruler ticks and hover bands use the same cell coordinates',()=>{
 const lines=[],rects=[],texts=[];let from;
 const c={save(){},restore(){},beginPath(){},rect(){},clip(){},setLineDash(){},moveTo(...p){from=p},lineTo(...p){lines.push([from,p])},stroke(){},fillRect(...p){rects.push(p)},strokeRect(){},fillText(...p){texts.push(p)},translate(){},rotate(){}};
 drawAxes(c,400,300,60,30,10,10,20,30,['Row','Column'],{kind:'row',index:6});
 assert.ok(lines.some(([a,b])=>a[0]===65&&a[1]===230&&b[0]===65&&b[1]===236));
 assert.ok(rects.some(r=>JSON.stringify(r)===JSON.stringify([60,90,300,10])));
 assert.ok(texts.some(t=>t[0]==='6'&&t[1]===54&&t[2]===95));
});

test('inline display help explains sign retention and cancellation',()=>{
 assert.match(reducerHelp('maxabs'),/保留正负号/);assert.match(reducerHelp('mean'),/抵消/);
 assert.match(paletteHelp('diverging'),/负值蓝/);assert.match(paletteHelp('indigo'),/从浅到深/);
});

test('tree expansion survives tensor rerender without changing snapshot defaults',()=>{
 const el=(title,open,parent=null)=>({open,parentElement:parent?{closest:()=>parent}:null,querySelector:()=>({textContent:title})});
 const state=new TreeState(),lm=el('LM Head (3)',true),ffn=el('FFN (8)',false);
 state.remember({querySelectorAll:()=>[lm,ffn]},'real');
 const lm2=el('LM Head (4)',false),ffn2=el('FFN (8)',true),root={querySelectorAll:()=>[lm2,ffn2]};state.restore(root,'real');assert.equal(lm2.open,true);assert.equal(ffn2.open,false);
 const other=el('LM Head (3)',false);state.restore({querySelectorAll:()=>[other]},'synthetic');assert.equal(other.open,false);
});

test('axis hover has one request in flight and coalesces to the latest target',async()=>{
 const requests=[],done=[],resolvers=[];
 globalThis.fetch=url=>{requests.push(url);return new Promise(resolve=>resolvers.push(()=>resolve({ok:true,json:async()=>({url})})));};
 const q=new AxisQueries();q.request('/a',x=>done.push(x.url));q.request('/b',x=>done.push(x.url));q.request('/c',x=>done.push(x.url));
 assert.deepEqual(requests,['/a']);resolvers.shift()();await new Promise(r=>setTimeout(r,0));assert.deepEqual(requests,['/a','/c']);resolvers.shift()();await new Promise(r=>setTimeout(r,0));assert.deepEqual(done,['/a','/c']);
});
function fixture(width=1440,saved={nav_width:260,inspector_width:296}){
 class Classes{set=new Set();contains(s){return this.set.has(s)}add(s){this.set.add(s)}remove(s){this.set.delete(s)}}
 class Element extends EventTarget{
  classList=new Classes();attrs=new Map();css=new Map();clientWidth=width;
  style={setProperty:(k,v)=>this.css.set(k,v)};
  setAttribute(k,v){this.attrs.set(k,v)}
  setPointerCapture(){}
 }
 const nav=new Element(),inspector=new Element(),workspace=new Element(),body=new Element();
 workspace.querySelector=s=>s==='#resize-nav'?nav:inspector;
 globalThis.document={body};globalThis.window={setTimeout,clearTimeout};
 const frames=new Map();let next=1,resize,mutation;
 globalThis.requestAnimationFrame=cb=>{const id=next++;frames.set(id,cb);return id};
 globalThis.cancelAnimationFrame=id=>frames.delete(id);
 globalThis.ResizeObserver=class{constructor(cb){resize=cb}observe(){}};
 globalThis.MutationObserver=class{constructor(cb){mutation=cb}observe(){}};
 const posts=[],errors=[];
 globalThis.fetch=async(url,options)=>{
  assert.equal(url,'/api/layout');
  if(options?.method==='POST'){saved=JSON.parse(options.body);posts.push(saved);}
  return {ok:true,json:async()=>({...saved})};
 };
 setupResizablePanels(workspace,s=>errors.push(s));
 const widths=()=>({nav_width:parseFloat(workspace.css.get('--panel-nav-width')),inspector_width:parseFloat(workspace.css.get('--panel-inspector-width'))});
 const send=(element,type,values={})=>{const event=new Event(type,{cancelable:true});for(const[k,v]of Object.entries(values))Object.defineProperty(event,k,{value:v});element.dispatchEvent(event);};
 const flush=()=>{for(const[id,cb]of [...frames]){frames.delete(id);cb();}};
 return{nav,inspector,workspace,body,send,flush,widths,posts,errors,resize:()=>resize(),mutation:()=>mutation()};
}

test('notation separates projection type and head identity',()=>{
 const q=weightNotation('b07.wq',5),k= weightNotation('b07.wk',5),v=weightNotation('b07.wv',5);
 assert.equal(q.plain,'W_q^(h=5)');assert.equal(k.plain,'W_k^(g=2)');assert.equal(v.plain,'W_v^(g=2)');
 assert.match(k.html,/<msubsup>/);assert.match(k.context,/h=4、5/);
 for(const role of ['gate','up','down']){const n=weightNotation(`b07.ffn.${role}.weight`,5);assert.equal(n.plain,`W_${role}`);assert.match(n.html,/<msub>/);}
 assert.equal(weightNotation('b07.p',5),null);
});

test('real graphs preserve FFN branches and all QKV attention operands',()=>{
 const f=realFlow(27,15,'ffn','b27.ffn.down');
 assert.ok(f.edges.some(([a,b])=>a==='b27.postnorm.output'&&b==='b27.ffn.up'));
 assert.ok(!f.edges.some(([a,b])=>a==='b27.ffn.gate'&&b==='b27.ffn.up'));
 const a=realFlow(27,15,'attention','b27.h15.p');
 assert.ok(a.edges.some(([x,y])=>x==='b27.h15.k.rope'&&y==='b27.h15.scores'));
 assert.ok(a.edges.some(([x,y])=>x==='b27.h15.v.linear'&&y==='b27.h15.pv'));
 assert.equal(weightNotation('b27.h15.wk',0).plain,'W_k^(g=7)');
});

test('real operator tabs and tree use the selected layer and real weight keys',()=>{
 const t=[{id:'b27.ffn.down.weight',name:'down',kind:'weight',scope:'b27'},{id:'b27.attn.o.output',name:'O output',inputs:{Input:'b27.attn.o.input',Weight:'b27.attn.o.weight'}}];
 assert.deepEqual(realTabs(t[0].id,t),[['Input','b27.ffn.down.input'],['Weight','b27.ffn.down.weight'],['Output','b27.ffn.down']]);
 assert.ok(realTabs(t[1].id,t).some(([label,id])=>label==='Weight'&&id==='b27.attn.o.weight'));
 const html=realTree(t,27,15,t[0].id,28,16);assert.match(html,/data-real-id="b27.ffn.down.weight"/);assert.match(html,/data-real-layer="0"/);assert.doesNotMatch(html,/b07\.p/);
});

test('pointer drag changes each panel in the correct direction and persists',async()=>{
 const f=fixture();await pause();
 f.send(f.nav,'pointerdown',{button:0,pointerId:1,clientX:260});
 f.send(f.nav,'pointermove',{pointerId:1,clientX:340});f.flush();
 assert.equal(f.widths().nav_width,340);
 f.send(f.nav,'pointerup',{pointerId:1});await pause();
 assert.equal(f.posts.at(-1).nav_width,340);assert.equal(f.body.classList.contains('resizing-panels'),false);
 f.send(f.inspector,'pointerdown',{button:0,pointerId:2,clientX:1100});
 f.send(f.inspector,'pointermove',{pointerId:2,clientX:1060});f.flush();
 f.send(f.inspector,'pointerup',{pointerId:2});await pause();
 assert.deepEqual(f.widths(),{nav_width:340,inspector_width:336});
 assert.deepEqual(f.posts.at(-1),f.widths());assert.deepEqual(f.errors,[]);
});

test('viewport shrink reserves main area and folding retains preferences',async()=>{
 const f=fixture(1440,{nav_width:400,inspector_width:360});await pause();
 assert.deepEqual(f.widths(),{nav_width:400,inspector_width:360});
 f.workspace.clientWidth=820;f.resize();
 assert.ok(f.widths().nav_width>=180&&f.widths().inspector_width>=220);
 assert.ok(f.widths().nav_width+f.widths().inspector_width+12+320<=820);
 f.workspace.classList.add('nav-hidden');f.mutation();
 assert.equal(f.widths().inspector_width,360);
 f.workspace.classList.remove('nav-hidden');f.workspace.clientWidth=1440;f.resize();
 assert.deepEqual(f.widths(),{nav_width:400,inspector_width:360});
});

test('keyboard limits and double-click restore keep panels in bounds',async()=>{
 const f=fixture(984);await pause();
 f.send(f.nav,'keydown',{key:'End'});assert.equal(f.widths().nav_width,356);
 f.send(f.inspector,'keydown',{key:'Home'});assert.equal(f.widths().inspector_width,220);
 f.send(f.inspector,'keydown',{key:'ArrowLeft'});assert.equal(f.widths().inspector_width,230);
 f.send(f.nav,'dblclick');await pause();assert.equal(f.widths().nav_width,260);
 assert.deepEqual(f.posts.at(-1),f.widths());
});

test('pointer release before animation frame saves last drag position',async()=>{
 const f=fixture();await pause();
 f.send(f.nav,'pointerdown',{button:0,pointerId:4,clientX:260});
 f.send(f.nav,'pointermove',{pointerId:4,clientX:310});
 f.send(f.nav,'pointerup',{pointerId:4});await pause();
 assert.equal(f.widths().nav_width,310);assert.equal(f.posts.at(-1).nav_width,310);
});
