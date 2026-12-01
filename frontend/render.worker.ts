import {color, type ColorOptions} from './color';
self.onmessage=(e:MessageEvent)=>{
 const {id,buffer,rows,cols,row,col,step,options}=e.data as {id:number,buffer:ArrayBuffer,rows:number,cols:number,row:number,col:number,step:number,options:ColorOptions};
 const a=new Float32Array(buffer),pixels=new Uint8ClampedArray(rows*cols*4);
 for(let y=0;y<rows;y++)for(let x=0;x<cols;x++){
  const i=y*cols+x,sourceRow=options.transpose?col+x*step:row+y*step,sourceCol=options.transpose?row+y*step:col+x*step;
  const masked=options.causal&&sourceCol>=sourceRow+step;
  const rgb=masked?(((x+y)%8<2)?[209,213,225]:[235,237,244]):color(a[i],options);
  pixels.set([...rgb,255],i*4);
 }
 const canvas=new OffscreenCanvas(cols,rows),ctx=canvas.getContext('2d')!;
 ctx.putImageData(new ImageData(pixels,cols,rows),0,0);
 const bitmap=canvas.transferToImageBitmap();
 self.postMessage({id,bitmap},{transfer:[bitmap]});
};
