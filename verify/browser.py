import json,os,platform,sys,subprocess,threading,tempfile,time,shutil
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path as P
code=P('korea_boundary.js').read_text(encoding='utf8')
alt="""function requireBoundary(ok, message){if(!ok)throw new Error(message)}
async function inflate(input,maximum){
 const body=new Response(input).body.pipeThrough(new DecompressionStream('deflate'));
 return boundedBytes({body},maximum);
}
"""+code[code.index('const DEGREES'):].replace('const requireBoundary = inflateRequire;\n','').replace('const raw = inflate(', 'const raw = await inflate(')
h=P('revgeo.html').read_text(encoding='utf8')
def section(a,b):return h[h.index(a):h.index(b)]
inputs=[section('async function processRecords(','function finishTask('),section('function getMemoryCache(','function openCacheDb('),section('function cacheTransaction(','async function writeDiskCache(')]
js=P('verify/inflate.js').read_text(encoding='utf8')
cache=P('verify/cache.js').read_text(encoding='utf8')
page="""<!doctype html><meta charset=utf-8><title>Local data checks</title><p>Running local comparison</p><script type=module src=/run.js></script>"""
run=js+'\nconst cacheRun='+cache+';\nconst inputs='+json.dumps(inputs)+""";
const send=(key,data)=>fetch('/result',{method:'POST',body:JSON.stringify([key,data])});
await send('agent',navigator.userAgent);
try{
 await send('page',await compare());
 await send('worker',await new Promise((ok,fail)=>{
 const w=new Worker('/worker.js',{type:'module'});w.onmessage=e=>{w.terminate();ok(e.data)};w.onerror=e=>fail(new Error(e.message||'worker'));
 }));
 await send('idb',await cacheRun(inputs));
 await send('done',true);
}catch(e){await send('error',String(e))}
"""
routes={'/':page,'/run.js':run,'/worker.js':js+"\ncompare().then(d=>postMessage(d),e=>postMessage({error:String(e)}))",'/main.js':code+'\nexport {inflate}', '/W1.js':alt+'\nexport {inflate}'}
routes.update({'/'+p.name:p.read_bytes() for p in P('data/korea-boundary-v4').glob('part-*.bin')})
event=threading.Event()
errors=[]
class Handler(BaseHTTPRequestHandler):
    protocol_version='HTTP/1.1'
    def log_message(self,*args):pass
    def do_GET(self):
        if self.path not in routes:return self.send_error(404)
        data=routes[self.path]
        mime='text/html' if self.path=='/' else 'text/javascript' if self.path.endswith('.js') else 'application/octet-stream'
        if isinstance(data,str):data=data.encode()
        self.send_response(200);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)))
        self.send_header('Cross-Origin-Opener-Policy','same-origin');self.send_header('Cross-Origin-Embedder-Policy','require-corp')
        self.end_headers();self.wfile.write(data)
    def do_POST(self):
        if self.path!='/result' or int(self.headers['Content-Length'])>100000:return self.send_error(400)
        k,v=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if k in ('page','worker','idb') and 'times' in v:
            for kind,i,s in v.pop('times'):
                print('SAMPLES',label+'-'+k+'-'+kind,i,json.dumps([s],separators=(',',':')),flush=True)
            if k!='idb' and (v.get('matches')!={'ok':540,'fail':0} or v.get('rejected')!=64):errors.append(k)
        if k=='error' or (k=='worker' and 'error' in v):errors.append(str(v))
        print('BROWSER',label,k,json.dumps(v),flush=True)
        self.send_response(204);self.end_headers()
        if k in ('error','done'):event.set()
server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
threading.Thread(target=server.serve_forever,daemon=True).start()
url='http://127.0.0.1:'+str(server.server_port)+'/'
def wait():
    if not event.wait(165):raise TimeoutError(label)
    if errors:raise RuntimeError(errors)
if sys.platform=='win32':
    label='Edge'
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        edge=next(x for x in [P(os.environ[k])/'Microsoft/Edge/Application/msedge.exe' for k in ('ProgramFiles(x86)','ProgramFiles')] if x.exists())
        p=subprocess.Popen([edge,'--headless=new','--no-first-run','--disable-gpu','--user-data-dir='+d,url],stderr=subprocess.DEVNULL)
        try:wait()
        finally:p.terminate()
elif sys.platform=='darwin':
    label='Safari'
    subprocess.run(['open','-a','Safari',url],check=True)
    wait()
    if platform.machine()=='arm64':
        label='iOSsim'
        event.clear()
        def sim(*args):return subprocess.check_output(['xcrun','simctl',*args],text=True,timeout=175)
        devices=json.loads(sim('list','devices','available','--json'))['devices']
        runtime,dev=next((a,b) for a in sorted(devices,reverse=True) if '.iOS-' in a for b in devices[a] if 'iPhone' in b['name'])
        print('SIMULATOR',runtime,dev['name'],flush=True)
        sim('bootstatus',dev['udid'],'-b');sim('openurl',dev['udid'],url);wait()
server.shutdown()
