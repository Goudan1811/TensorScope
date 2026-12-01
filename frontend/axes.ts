import {axisTicks,minorTicks,visibleMatrix,type PlotTarget} from './plot-geometry';
/** Attached rulers, grid guides and a cell-aligned focus band share one geometry. */
export function drawAxes(ctx:CanvasRenderingContext2D,W:number,H:number,ox:number,oy:number,u:number,ru:number,h:number,w:number,axes:string[],focus:PlotTarget|null){
 const b=visibleMatrix(W,H,ox,oy,u,ru,h,w);if(!b)return;
 const c0=Math.max(0,Math.floor((b.left-ox)/u)),c1=Math.min(w,Math.ceil((b.right-ox)/u));
 const r0=Math.max(0,Math.floor((b.top-oy)/ru)),r1=Math.min(h,Math.ceil((b.bottom-oy)/ru));
 const columns=axisTicks(c0,c1,u,64).filter(c=>ox+(c+.5)*u>=b.left&&ox+(c+.5)*u<=b.right);
 const rows=axisTicks(r0,r1,ru,28).filter(r=>oy+(r+.5)*ru>=b.top&&oy+(r+.5)*ru<=b.bottom);
 ctx.save();ctx.beginPath();ctx.rect(b.left,b.top,b.right-b.left,b.bottom-b.top);ctx.clip();
 ctx.strokeStyle='rgba(70,80,110,.22)';ctx.lineWidth=.7;ctx.setLineDash([2,4]);ctx.beginPath();
 for(const c of columns){const x=ox+(c+.5)*u;ctx.moveTo(x,b.top);ctx.lineTo(x,b.bottom);}
 for(const r of rows){const y=oy+(r+.5)*ru;ctx.moveTo(b.left,y);ctx.lineTo(b.right,y);}ctx.stroke();ctx.setLineDash([]);
 const focusRow=focus?.kind==='row'?focus.index:focus?.kind==='scalar'?focus.row:null;
 const focusCol=focus?.kind==='column'?focus.index:focus?.kind==='scalar'?focus.col:null;
 ctx.fillStyle='rgba(92,65,205,.14)';ctx.strokeStyle='#7860cf';ctx.lineWidth=1;
 if(focusRow!==null){const y=oy+focusRow*ru;ctx.fillRect(b.left,y,b.right-b.left,Math.max(1,ru));ctx.strokeRect(b.left,y,b.right-b.left,Math.max(1,ru));}
 if(focusCol!==null){const x=ox+focusCol*u;ctx.fillRect(x,b.top,Math.max(1,u),b.bottom-b.top);ctx.strokeRect(x,b.top,Math.max(1,u),b.bottom-b.top);}
 ctx.restore();ctx.save();ctx.strokeStyle='#8892a8';ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(b.left,b.top);ctx.lineTo(b.left,b.bottom);ctx.lineTo(b.right,b.bottom);
 // Every resolvable element gets a short tick; labels remain density limited.
 for(const r of minorTicks(r0,r1,ru)){const y=oy+(r+.5)*ru;if(y<b.top||y>b.bottom)continue;ctx.moveTo(b.left-3,y);ctx.lineTo(b.left,y);}
 for(const c of minorTicks(c0,c1,u)){const x=ox+(c+.5)*u;if(x<b.left||x>b.right)continue;ctx.moveTo(x,b.bottom);ctx.lineTo(x,b.bottom+3);}
 for(const r of rows){const y=oy+(r+.5)*ru;ctx.moveTo(b.left-6,y);ctx.lineTo(b.left,y);}
 for(const c of columns){const x=ox+(c+.5)*u;ctx.moveTo(x,b.bottom);ctx.lineTo(x,b.bottom+6);}ctx.stroke();
 ctx.fillStyle='#596278';ctx.font='11px Segoe UI';ctx.textBaseline='middle';ctx.textAlign='right';
 for(const r of rows)ctx.fillText(String(r),b.left-8,oy+(r+.5)*ru);
 ctx.textAlign='center';for(const c of columns)ctx.fillText(String(c),ox+(c+.5)*u,b.bottom+15);
 ctx.fillText(axes[1]||'Index',(b.left+b.right)/2,b.bottom+29);ctx.save();ctx.translate(b.left-39,(b.top+b.bottom)/2);ctx.rotate(-Math.PI/2);ctx.fillText(axes[0]||'Index',0,0);ctx.restore();
 // Explicit current index, including indices between major tick labels.
 if(focusRow!==null){const y=oy+(focusRow+.5)*ru;ctx.fillStyle='#eee8ff';ctx.fillRect(b.left-37,y-8,34,16);ctx.fillStyle='#4933b5';ctx.textAlign='right';ctx.fillText(String(focusRow),b.left-6,y);}
 if(focusCol!==null){const x=ox+(focusCol+.5)*u;ctx.fillStyle='#eee8ff';ctx.fillRect(x-20,b.bottom+7,40,16);ctx.fillStyle='#4933b5';ctx.textAlign='center';ctx.fillText(String(focusCol),x,b.bottom+15);}
 ctx.restore();
}
