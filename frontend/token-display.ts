/** Reverse the pinned Qwen ByteLevel alphabet without loading an ML runtime. */
const byteAlphabet=new Map<string,number>();
const original=[...Array.from({length:94},(_,i)=>33+i),...Array.from({length:12},(_,i)=>161+i),...Array.from({length:82},(_,i)=>174+i)];
const visible=new Set(original);let extra=256;
for(const b of original)byteAlphabet.set(String.fromCodePoint(b),b);
for(let b=0;b<256;b++)if(!visible.has(b))byteAlphabet.set(String.fromCodePoint(extra++),b);

export function tokenBytes(raw:string):number[]|null{
 const values:number[]=[];for(const c of raw){const b=byteAlphabet.get(c);if(b===undefined)return null;values.push(b);}return values;
}
export function visibleTokenText(text:string){
 // JSON escapes distinguish actual newlines from a literal backslash followed by n.
 return JSON.stringify(text).slice(1,-1).replace(/ /g,'␠');
}
export function describeToken(raw:string){
 const bytes=tokenBytes(raw),hex=bytes?.map(b=>b.toString(16).toUpperCase().padStart(2,'0')).join(' ')||'';
 if(/^<\|.*\|>$/.test(raw))return {readable:raw,hex:'特殊标记（非普通文本字节）',fragment:false};
 if(!bytes)return {readable:visibleTokenText(raw),hex:'此token不属于ByteLevel字母表，原样保留',fragment:false};
 try{return {readable:visibleTokenText(new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(new Uint8Array(bytes))),hex,fragment:false};}
 catch{return {readable:`[UTF-8 字节片段: ${hex}]`,hex,fragment:true};}
}
export function tokenLines(ids:number[],tokens:string[],mode:'readable'|'raw'|'bytes'='readable'){
 return ids.map((id,i)=>{
  const raw=tokens[i];if(raw===undefined)return `${i}: ${id}  [缺少原始token记录]`;
  const token=describeToken(raw);return `${String(i).padStart(4,' ')}: ${String(id).padStart(6,' ')}  ${mode==='raw'?JSON.stringify(raw):mode==='bytes'?token.hex:token.readable}`;
 }).join('\n');
}
