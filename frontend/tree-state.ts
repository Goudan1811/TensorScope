/** Stable detail paths survive DOM replacement, tensor selection and snapshot switching. */
export class TreeState {
 private saved=new Map<string,boolean>();
 private key(el:HTMLDetailsElement,scope:string){
  const parts:string[]=[];let current:HTMLDetailsElement|null=el;
  while(current){parts.unshift((current.querySelector(':scope > summary')?.textContent||'').replace(/[\ue000-\uf8ff]/g,'').replace(/\s*\(\d+\)\s*$/,'').trim());current=current.parentElement?.closest('details')||null;}
  return scope+'|'+JSON.stringify(parts);
 }
 remember(root:HTMLElement,scope:string){if(scope)root.querySelectorAll<HTMLDetailsElement>('details').forEach(el=>this.saved.set(this.key(el,scope),el.open));}
 restore(root:HTMLElement,scope:string){root.querySelectorAll<HTMLDetailsElement>('details').forEach(el=>{const value=this.saved.get(this.key(el,scope));if(value!==undefined)el.open=value;});}
}
