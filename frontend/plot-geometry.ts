/** Tick density follows actual pixel spacing; singleton/thin dimensions never overlap. */
export function axisTicks(start:number,end:number,unit:number,minPixels:number){
 if(end<=start||unit<=0)return [];
 const raw=Math.max(1,minPixels/unit),power=10**Math.floor(Math.log10(raw));
 const step=[1,2,5,10].map(v=>v*power).find(v=>v>=raw)!;
 const ticks:number[]=[];for(let i=Math.ceil(start/step)*step;i<end&&ticks.length<100;i+=step)ticks.push(Math.round(i));
 return ticks.length?ticks:[Math.max(start,Math.min(end-1,Math.round((start+end-1)/2)))];
}
export function visibleMatrix(W:number,H:number,ox:number,oy:number,unit:number,rowUnit:number,h:number,w:number){
 const left=Math.max(50,ox),right=Math.min(W-22,ox+w*unit),top=Math.max(22,oy),bottom=Math.min(H-34,oy+h*rowUnit);
 return right>left&&bottom>top?{left,right,top,bottom}:null;
}
export function minorTicks(start:number,end:number,unit:number,minPixels=4){
 if(unit<minPixels)return [];
 return Array.from({length:Math.min(1500,Math.max(0,Math.ceil(end)-Math.ceil(start)))},(_,i)=>Math.ceil(start)+i);
}
export function hoverTarget(x:number,y:number,W:number,H:number,ox:number,oy:number,unit:number,rowUnit:number,h:number,w:number){
 const row=Math.floor((y-oy)/rowUnit),col=Math.floor((x-ox)/unit);
 const box=visibleMatrix(W,H,ox,oy,unit,rowUnit,h,w);if(!box)return null;
 if(x>=box.left-50&&x<box.left&&y>=box.top&&y<box.bottom&&row>=0&&row<h)return {kind:'row' as const,index:row};
 if(y>=box.bottom&&y<=box.bottom+34&&x>=box.left&&x<box.right&&col>=0&&col<w)return {kind:'column' as const,index:col};
 if(x>=box.left&&x<box.right&&y>=box.top&&y<box.bottom&&row>=0&&row<h&&col>=0&&col<w)return {kind:'scalar' as const,row,col};
 return null;
}
export type PlotTarget=NonNullable<ReturnType<typeof hoverTarget>>;
