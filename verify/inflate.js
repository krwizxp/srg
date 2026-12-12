async function compare(){
const [a,b]=await Promise.all([import('/main.js'),import('/W1.js')]);
const samples=[],bad=[],times=[],matches={ok:0,fail:0};
let seed=261212;
const next=()=>seed=(Math.imul(seed,1664525)+1013904223)>>>0;
for(let j=0;j<96;j++){
 const arr=new Uint8Array(await(await fetch('/part-'+String(j).padStart(3,'0')+'.bin')).arrayBuffer());
 const dv=new DataView(arr.buffer),n=dv.getUint32(12,true);
 for(let k=0;k<n;k++){
  const p=64+12*k, start=dv.getUint32(p,true),len=dv.getUint32(p+4,true),size=dv.getUint32(p+8,true);
  samples.push([arr.subarray(start,start+len),size]);
 }
}
for(const [tag,group,n] of [['mixed',samples,384]]){
 for(let i=-4;i<24;i++){
  const block=Array.from({length:n},()=>group[next()%group.length]);
  const r={};
  for(const nm of ((next()&1024)?['main','W1']:['W1','main'])){
   let total=0;
   const start=performance.now();
   if(nm==='main'){for(const [x,size] of block)total+=a.inflate(x,size).length}
   else{for(const [x,size] of block)total+=(await b.inflate(x,size)).length}
   r[nm]=[performance.now()-start];
   if(total!==block.reduce((acc,p)=>acc+p[1],0))throw new Error('length');
  }
  if(i>=0)times.push([tag,i,r]);
 }
}
for(let k=0;k<16;k++){
 const [x,n]=samples[1413*k];
 const corrupt=x.slice();corrupt[corrupt.length-1]^=1;
 const extra=new Uint8Array(x.length+1);extra.set(x);
 for(const [t,buf,max] of [['short',x.subarray(0,-1),n],['checksum',corrupt,n],['tail',extra,n],['size',x,n-1]]){
  const codes=[t];
  for(const fn of [a.inflate,b.inflate]){
   try{await fn(buf,max);codes.push('accepted')}catch(e){codes.push(e.name+' '+e.message.slice(0,100))}
  }bad.push(codes);
 }
}
const step=47;
for(let k=0;k<samples.length;k+=step){
 const [x,n]=samples[k];
 try{
 const r=a.inflate(x,n),s=await b.inflate(x,n);
 if(r.length===n&&s.length===n&&r.every((v,i)=>v===s[i]))matches.ok++;else matches.fail++;
 }catch(e){matches.fail++;}
}
return {times,matches,rejected:bad.filter(a=>a[1]!='accepted'&&a[2]!='accepted').length,changed:bad.filter(a=>a[1]!=a[2]).length}
}
