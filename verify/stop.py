"""One-shot comparison in disposable runner directories. No writes to checkout."""
import os, sys, json, shutil, hashlib, platform, subprocess, time, random, statistics, itertools, math, tempfile
from pathlib import Path
root=Path.cwd()
assets=root/'verify'
tmp=tempfile.TemporaryDirectory()
work=Path(tmp.name)
win=sys.platform=='win32'
host=next(s.split()[1] for s in subprocess.check_output(['rustc','-vV'],text=True).splitlines() if s.startswith('host:'))
print('PLATFORM',host,platform.platform(),os.cpu_count(),flush=True)
def sha(x):return hashlib.sha256(x).hexdigest()
def prepare(nm,patches):
    d=work/nm
    d.mkdir()
    for f in ['Cargo.toml','Cargo.lock','clippy.toml']:
        shutil.copy2(root/f,d/f)
    for tree in ['src','examples','.cargo']:
        if (root/tree).exists():shutil.copytree(root/tree,d/tree)
    for patch in patches:
        subprocess.run(['git','apply','--whitespace=nowarn',str(assets/(patch+'.patch'))],cwd=d,check=True)
    return d
def build(d,app,profile=False,env=None):
    args=['build-pgo'] if profile else ['build','--release','--frozen','--bin',app,'--target',host]
    subprocess.run(['cargo']+args,cwd=d,env=env,check=True)
    exe=d/'target'/host/'release'/(app+('.exe' if win else ''))
    return exe
def package(d,exe):
    env=dict(os.environ,CARGO_TARGET_DIR=str(d/'target'/host))
    subprocess.run(['cargo','run','--frozen','--example','package_artifact','--',d.name],cwd=d,env=env,check=True)
    arc=next((d/'artifacts').glob('*'))
    if win:assert arc.read_bytes()==exe.read_bytes()
    else:
        import tarfile
        with tarfile.open(arc) as tf:assert tf.extractfile(d.name).read()==exe.read_bytes()
    print('SIZE',d.name,exe.stat().st_size,arc.stat().st_size,flush=True)
def timed(argv,d,env=None):
    start=time.perf_counter_ns()
    if not win:
        with tempfile.TemporaryFile() as output, tempfile.TemporaryFile() as errors:
            start=time.perf_counter_ns()
            proc=subprocess.Popen(argv,cwd=d,stdout=output,stderr=errors,env=env)
            _,status,usage=os.wait4(proc.pid,0)
            proc.returncode=os.waitstatus_to_exitcode(status)
            elapsed=round((time.perf_counter_ns()-start)/1e6,5)
            output.seek(0);errors.seek(0)
            return proc.returncode,output.read(),errors.read(),[elapsed,usage.ru_maxrss//(1024 if sys.platform=='darwin' else 1)]
    proc=subprocess.Popen(argv,cwd=d,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env)
    out,err=proc.communicate(timeout=60)
    elapsed=round((time.perf_counter_ns()-start)/1e6,5)
    if win:
        import ctypes as c
        class Counters(c.Structure):
            _fields_=[('cb',c.c_uint32),('faults',c.c_uint32),('peak',c.c_size_t),('tail',c.c_size_t*7)]
        v=Counters()
        v.cb=c.sizeof(v)
        ok=c.windll.psapi.GetProcessMemoryInfo(c.c_void_p(int(proc._handle)),c.byref(v),v.cb)
        rss=v.peak//1024 if ok else None
    return proc.returncode,out,err,[elapsed,rss]
def bench(label,paths,rounds,fn):
    rng=random.Random(261213)
    orders=list(itertools.permutations(paths))
    assert rounds%len(orders)==0
    samples=[]
    for loop in range(-1,rounds//len(orders)):
        rng.shuffle(orders)
        for seq in (orders[:6] if loop<0 else orders):
            row={name:fn(name,paths[name]) for name in seq}
            if loop>=0:samples.append(row)
    for i in range(0,len(samples),10):
        print('SAMPLES',label,i,json.dumps(samples[i:i+10],separators=(',',':')),flush=True)
    for n in paths:
        ms=[v[n][0] for v in samples]
        print('TIMING',label,n,len(ms),statistics.median(ms),sorted(ms)[math.ceil(len(ms)*.95)-1],sum(m>=100 for m in ms),flush=True)
import base64,re
paths={}
for nm,patch in [('main',[]),('S3',['S3']),('S13',['S1','S3'])]:
    d=prepare(nm,patch)
    shutil.copytree(root/'data',d/'data')
    if 'S1' in patch:
        compact=base64.b64decode(re.search(r'fromBase64\("([^"]+)"',(root/'korea_boundary.js').read_text(encoding='utf8'))[1])
        assert sha(compact)=='9ed9a6af4fbfd5e93d299fd72f9c5baee7f9fb993eb763e337d48f0ebd8201d4'
        (d/'data/korea-boundary-v4/compact.bin').write_bytes(compact)
    cmd=d/'src/command.rs';batch=d/'src/batch.rs'
    old='regenerate_with_count(&mut output_file, rng, count, false, &mut out)'
    new="""
        let prior=regenerate_with_count(&mut output_file,rng,count,count==1000000,&mut out);
        if count==20000 {
            let err=prior.err().expect("missing injected failure");
            assert!(err.to_string().contains("fixture failure"));
        } else { prior?; }
        regenerate_with_count(&mut output_file,rng,7,false,&mut out)
    """
    assert old in cmd.read_text(encoding='utf8')
    cmd.write_text(cmd.read_text(encoding='utf8').replace(old,new),encoding='utf8')
    text=batch.read_text(encoding='utf8').replace('if cancel_on_enter && stdin().is_terminal()', 'if cancel_on_enter')
    key='let mut chunk = WorkerChunk::default();'
    assert key in text
    text=text.replace(key,'''if requested_count==20000 && worker_idx==0 {return Err(AppError::message("fixture failure"));}
                        '''+key)
    batch.write_text(text,encoding='utf8')
    exe=build(d,'srg')
    dest=work/'random_data.txt'
    for kind in ['cancel','error']:
        samples=[]
        for i in range(18):
            dest.unlink(missing_ok=True)
            p=subprocess.Popen([exe,'generate','1000000' if kind=='cancel' else '20000'],cwd=work,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
            if kind=='cancel':
                assert 'Enter' in p.stdout.readline().decode('utf8')+p.stdout.readline().decode('utf8')
                time.sleep([0,.001,.005,.015,.04,.08][i%6])
            t=time.perf_counter()
            out,err=p.communicate(b'\n' if kind=='cancel' else None,timeout=25)
            took=round(1000*(time.perf_counter()-t),2)
            assert p.returncode==0,(nm,kind,p.returncode,err[:140])
            b=dest.read_bytes();n=b.count('NMS 은하 좌표: '.encode())
            assert n>=7 and b.count(b'\n')==17*n and b.startswith(b'\xef\xbb\xbf')
            assert '총 7건 생성 완료'.encode() in out
            if kind=='cancel':
                assert ('중단했습니다. 총 '+str(n-7)+'건').encode() in out
            samples.append([n-7,took])
        print('OUTPUT',nm,kind,json.dumps(samples),flush=True)
