export type ColorOptions={min:number,max:number,scale:'linear'|'log',palette:'indigo'|'diverging',causal:boolean,transpose:boolean,linthresh?:number};
export function threshold(o:ColorOptions){return Math.max(Number.MIN_VALUE,o.linthresh??Math.max(Math.abs(o.min),Math.abs(o.max),1e-300)/1000);}
export function transform(x:number,o:ColorOptions){return o.scale==='log'?Math.sign(x)*Math.log1p(Math.abs(x)/threshold(o)):x;}
export function inverse(x:number,o:ColorOptions){return o.scale==='log'?Math.sign(x)*Math.expm1(Math.abs(x))*threshold(o):x;}
export function fraction(x:number,o:ColorOptions){const lo=transform(o.min,o),hi=transform(o.max,o);return (transform(x,o)-lo)/(hi-lo||1);}
export function valueAt(t:number,o:ColorOptions){return inverse(transform(o.min,o)+(transform(o.max,o)-transform(o.min,o))*t,o);}
export function formatValue(v:number){if(v===0)return '0';return Math.abs(v)>=1e5||Math.abs(v)<1e-3?v.toExponential(2):Number(v.toPrecision(4)).toString();}
export function colorTicks(o:ColorOptions,height:number){
 const candidates=o.scale==='linear'?Array.from({length:height>300?9:5},(_,i)=>o.min+(o.max-o.min)*i/(height>300?8:4)):[o.min,o.max,0,...[1,.1,.01,.001].flatMap(f=>[-f*Math.max(Math.abs(o.min),Math.abs(o.max)),f*Math.max(Math.abs(o.min),Math.abs(o.max))])];
 const sorted=[...new Set(candidates)].filter(v=>v>=o.min&&v<=o.max).sort((a,b)=>fraction(a,o)-fraction(b,o));
 const spacing=Math.min(height<220?14:22,height/2),hasZero=o.min<0&&o.max>0;
 const picked:number[]=[];for(const v of sorted){if(v===o.max)continue;if(hasZero&&v!==0&&v!==o.min&&Math.abs(fraction(v,o)-fraction(0,o))*height<spacing)continue;if(!picked.length||v===0||(fraction(v,o)-fraction(picked.at(-1)!,o))*height>=spacing)picked.push(v);}
 if(picked.length&&picked.at(-1)!==0&&(1-fraction(picked.at(-1)!,o))*height<spacing)picked.pop();picked.push(o.max);return picked;
}
export function color(v:number,o:ColorOptions):[number,number,number]{
 if(!Number.isFinite(v))return [224,227,235];
 const t=Math.max(0,Math.min(1,fraction(v,o)));
 const stops=o.palette==='indigo'?[[248,248,255],[197,193,242],[113,100,214],[50,28,145]]:[[48,92,179],[242,245,250],[211,66,79]];
 const p=t*(stops.length-1),i=Math.min(stops.length-2,Math.floor(p)),f=p-i;
 return stops[i].map((n,k)=>Math.round(n+(stops[i+1][k]-n)*f)) as [number,number,number];
}
