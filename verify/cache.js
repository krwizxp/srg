async ([source,mem,read])=>{
 const compact=source.replace('let diskHits = 0;', 'let diskHits = 0, pending = 0;')
 .replace('if (!row) continue;', 'if (!row) {unresolved[pending++]=i;continue;}')
 .replace(/}\s*if \(isCurrent\(\)\) queuePage\(\);\s*for \(let i = 0; i < total && isCurrent\(\); i\+\+\) \{\s*if \(records\[i\].result\) continue;/,'unresolved.length=pending;} if (isCurrent()) queuePage(); for(let pos=0;pos<unresolved.length && isCurrent();pos++){const i=unresolved[pos];')
 .replaceAll('i--;','pos--;');
 if(!compact.includes('const i=unresolved[pos]')||compact.includes('i--;'))throw new Error('rewrite');
 const harness=`
 const fmt=String,noop=()=>{},announceStatus=noop,paintStatus=noop,showStatus=noop,queuePage=noop,yieldToMain=noop,pageFrame=null,CONFIG={REVERSE_ZOOM:14,CACHE_STORE:"entries",CACHE_MAX:10000,CACHE_TTL_MS:2592000000},srStatus={};
 let state,parsedCache,log,disk,mode,navigator;
 const parseGeocode=v=>v, errorMessage=String;
 const commitResult=(i,p)=>{state.records[i].result=p;state.processed++;log.indices.push(i)};
 const pauseTask=async()=>{state.status="running";log.paused++;if(log.paused>1)navigator.onLine=true};
 const fetchWithRetry=async url=>{log.fetch.push(url);return {id:url}};
 const openCacheDb=async()=>globalThis.localDB;
 const CACHE_KEY_PREFIX="k:",CACHE_PRUNE_EVERY=1000,cacheRowCeiling=null,isValidGeocode=x=>!!x,on=(o,...args)=>o.addEventListener(...args);
  const writeDiskCache=async batch=>{log.write.push(...batch.map(r=>r.cacheKey))};
 const finishTask=(_m,type)=>{log.finished=type};
 `+mem+read;
 const build=src=>new Function(harness+src+`
 return async function(opts){
 const {records,hits,files,action}=opts;
 mode=action;navigator={onLine:mode!=="offline"};
 parsedCache=new Map(hits);disk=files;log={indices:[],fetch:[],paused:0,write:[]};
 state={records,task:{controller:new AbortController()},generation:0,processed:0,status:'running',isRunning:true};
 const start=performance.now();await processRecords(state.task);const ms=performance.now()-start;
 return {ms,log};
 }`)();
 const fn={main:build(source),W2:build(compact)},times=[],checks=[];
 function prepare(kind,action,n=5000){
 const records=[],hits=new Map(),files=new Map();
 for(let i=0;i<n;i++){
 const key=String(kind==="duplicate"?i%37:i);
 const rec={cacheKey:key,latStr:key,lonStr:"127"};records.push(rec);
 const val={parsed:{id:key},savedAt:Date.now()};
 if(kind==='memory'||(kind==='mixed'&&i%3===0))hits.set(key,val);
 else if(kind==='disk'||(kind==='mixed'&&i%3===1))files.set(key,val)
 }
 return {records,hits,files,action};
 }
 globalThis.localDB=await new Promise((ok,fail)=>{
 const req=indexedDB.open('probe',1);
 req.onupgradeneeded=()=>req.result.createObjectStore('entries',{keyPath:'key'});
 req.onsuccess=()=>ok(req.result);req.onerror=()=>fail(req.error);
 });
 for(const kind of ['memory','disk','mixed','duplicate','miss']){
  const o=prepare(kind,'normal');
  await new Promise((ok,fail)=>{
    const t=localDB.transaction('entries','readwrite'),store=t.objectStore('entries');
    store.clear();for(const [k,v] of o.files)store.put({key:'k:'+k,...v});
    t.oncomplete=ok;t.onerror=()=>fail(t.error);
  });
  for(let j=-4;j<24;j++){
   if(j%4==0)await new Promise(r=>setTimeout(r,0));
   const r={};let ref;
   for(const variant of j%2?['main','W2']:['W2','main']){
    let sum=0,result;
    for(let repeat=0;repeat<3;repeat++){
      result=await fn[variant](o);sum+=result.ms;
    }
    const signature=JSON.stringify([result.log,o.records.map(a=>a.result?.id)]);
    if(ref!==undefined&&signature!==ref)throw new Error('different '+kind);
    if(result.log.fetch.length!==({memory:0,disk:0,mixed:1666,duplicate:37,miss:5000})[kind])throw new Error(kind+' hit mismatch '+result.log.fetch.length); if(result.log.indices.length!==5000)throw new Error('count');
    ref=signature;r[variant]=[sum];
   }
   if(j>=0)times.push([kind,j,r])
  }
 }
 localDB.close();return {times};
}