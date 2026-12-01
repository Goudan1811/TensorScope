export class Tooltip {
 readonly element:HTMLDivElement;
 constructor(){this.element=document.createElement('div');this.element.className='tensor-tooltip';this.element.setAttribute('role','tooltip');this.element.hidden=true;document.body.append(this.element);}
 show(title:string,rows:[string,string][],x:number,y:number){
  this.element.replaceChildren();const heading=document.createElement('strong');heading.textContent=title;this.element.append(heading);
  for(const[label,value]of rows){const line=document.createElement('div'),key=document.createElement('span'),val=document.createElement('b');key.textContent=label;val.textContent=value;line.append(key,val);this.element.append(line);}
  this.element.hidden=false;this.move(x,y);
 }
 move(x:number,y:number){if(this.element.hidden)return;const r=this.element.getBoundingClientRect();this.element.style.left=Math.max(8,Math.min(x+16,window.innerWidth-r.width-8))+'px';this.element.style.top=Math.max(8,Math.min(y+18,window.innerHeight-r.height-8))+'px';}
 hide(){this.element.hidden=true;}
}
/** One row/column request in flight, with only the latest hover queued. */
export class AxisQueries {
 private active=false;private queued:{url:string,done:(data:any)=>void}|null=null;private cache=new Map<string,any>();
 request(url:string,done:(data:any)=>void){if(this.cache.has(url)){done(this.cache.get(url));return;}this.queued={url,done};void this.drain();}
 cancel(){this.queued=null;}
 private async drain(){if(this.active||!this.queued)return;this.active=true;const job=this.queued;this.queued=null;
  try{const r=await fetch(job.url);if(!r.ok)throw new Error('统计读取失败');const data=await r.json();this.cache.set(job.url,data);while(this.cache.size>128)this.cache.delete(this.cache.keys().next().value!);job.done(data);}
  catch{job.done({error:true});}finally{this.active=false;void this.drain();}
 }
}
