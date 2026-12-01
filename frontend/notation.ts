/** Public mathematical names. h: zero-based query head; g: zero-based shared KV head. */
export function weightNotation(id:string,queryHead:number){
 const attention=/^b\d+\.(?:h\d+\.)?w([qkv])$/.exec(id);
 const ffn=/^b\d+\.ffn\.(gate|up|down)\.weight$/.exec(id);
 const full=/^b\d+\.attn\.([qkvo])\.weight$/.exec(id);
 if(!attention&&!ffn&&!full)return null;
 const role=attention?.[1]||ffn?.[1]||full![1];
 const description:Record<string,string>={q:'查询投影',k:'键投影',v:'值投影',o:'注意力输出投影',gate:'门控投影',up:'升维投影',down:'降维投影'};
 const encodedHead=/\.h(\d+)\./.exec(id);const selectedHead=encodedHead?Number(encodedHead[1]):queryHead;
 const index=attention?(role==='q'?selectedHead:Math.floor(selectedHead/2)):null;
 const letter=role==='q'?'h':'g';
 const superscript=index===null?'':`<mrow><mo>(</mo><mi>${letter}</mi><mo>=</mo><mn>${index}</mn><mo>)</mo></mrow>`;
 const plain=`W_${role}${index===null?'':`^(${letter}=${index})`}`;
 const html=`<math class="weight-symbol" display="inline" aria-label="${plain}"><${index===null?'msub':'msubsup'}><mi>W</mi><mtext>${role}</mtext>${superscript}</${index===null?'msub':'msubsup'}></math>`;
 const context=index===null?(full?'当前Transformer块的完整注意力权重':'当前Transformer块内的FFN权重'):role==='q'?`查询头 h=${index}`:`共享KV头 g=${index}；当前模型由查询头 h=${index*2}、${index*2+1} 共享`;
 return {html,plain,description:description[role],implementation:`${role}_proj.weight`,context};
}
