"""Resumable V4-Lite search. Run beside Main_test.py and Main_lite.py."""
import argparse, csv, hashlib, itertools, json, math, os, random, re, subprocess, sys, fcntl, signal
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SPACE=dict(alpha=[.01,.025,.05,.1,.15,.2,.3,.4,.5,.6,.7,.8,.85,.9,.95,.975,.99],rho=[.01,.025,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.975,1],diffusion_steps=[1,2,3,4,5,6,8,10,12],lambda_mod=[.00001,.0001,.0005,.001,.005,.01,.025,.05,.1,.25,.5,1,2],lambda_proto=[.00001,.0001,.0005,.001,.0025,.005,.01,.025,.05,.1,.2,.5,1,2],proto_temperature=[.05,.075,.1,.15,.2,.25,.3,.4,.5,.7,1],stats_strength=[.05,.1,.2,.25,.5,.75,1,1.5,2,3,4,6,8])
DATA=['BZR','citeseer','cora','cornell','football','gene','karate','polbooks','texas','washington','wisconsin']
MET=['PUR','ACC','NMI','ARI','AMI','F_score','Pair_F1']
def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()[:24]
def save(p,x):
    t=p.with_suffix(p.suffix+'.tmp'); t.write_text(json.dumps(x,indent=2,allow_nan=False)); t.replace(p)
def csvsave(p,rows):
    if not rows:return
    t=p.with_suffix('.tmp'); keys=list(dict.fromkeys(k for r in rows for k in r))
    with t.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    t.replace(p)
def peak(r):return max(r['runs'],key=lambda x:(x['PUR'],-x['seed']))
def mean(r):return sum(x['PUR'] for x in r['runs'])/len(r['runs'])
def sd(r):return (sum((x['PUR']-mean(r))**2 for x in r['runs'])/len(r['runs']))**.5
def rank(r):return (mean(r),-sd(r),peak(r)['PUR'])
def summarize(out,records):
    allrows=[]; runs=[]; best=[]; means=[]; params={}
    for d,rs in records.items():
        if not rs:continue
        def row(r):
            return dict(dataset=d,stage=r['stage'],epochs=r['epochs'],**r['params'],**peak(r),**{m+'_mean':sum(x[m] for x in r['runs'])/len(r['runs']) for m in MET},**{m+'_std':(sum((x[m]-sum(y[m] for y in r['runs'])/len(r['runs']))**2 for x in r['runs'])/len(r['runs']))**.5 for m in MET},result_path=r['result_path'])
        a=max(rs,key=lambda r:(peak(r)['PUR'],*rank(r))); b=max(rs,key=rank)
        best.append(row(a));means.append(row(b));params[d]={'overall':a,'best_mean':b}
        for r in rs:
            allrows.append(row(r));runs.extend(dict(dataset=d,stage=r['stage'],epochs=r['epochs'],**r['params'],**x) for x in r['runs'])
    for name,rows in [('best_per_dataset',best),('best_mean_per_dataset',means),('all_results',allrows),('all_runs',runs)]:csvsave(out/(name+'.csv'),rows)
    save(out/'best_params.json',params)
def broad(rng,n):
    cols=[]
    for v in SPACE.values():
        c=(v*((n+len(v)-1)//len(v)))[:n];rng.shuffle(c);cols.append(c)
    return [dict(zip(SPACE,x)) for x in zip(*cols)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--datasets',nargs='+',default=DATA);p.add_argument('--broad',type=int,default=800);p.add_argument('--refine',type=int,default=320);p.add_argument('--long',type=int,default=60);p.add_argument('--extra',type=int,default=20);p.add_argument('--times',type=int,default=3);p.add_argument('--device',default='cuda');p.add_argument('--anchors',default='Log/GridSearch_Stats_Final/best_params.json');p.add_argument('--output',default='Log/GridSearch_Stats_Lite');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    os.chdir(ROOT)
    if a.smoke:a.broad,a.refine,a.long,a.extra,a.times=1,0,0,0,1;a.output='Log/GridSearch_Stats_Lite_Smoke'
    if min(a.broad,a.refine,a.long,a.extra)<0 or a.times<1: p.error('invalid budgets')
    for f in ['Main_test.py','Main_lite.py','TestModel/Diffusion.py','TestModel/Loss.py']:
        if not Path(f).is_file():raise SystemExit('Missing '+f)
    out=Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);(out/'experiments').mkdir(exist_ok=True);(out/'logs').mkdir(exist_ok=True)
    lock=(out/'search.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    anchorpath=Path(a.anchors); anchors=json.loads(anchorpath.read_text()) if anchorpath.exists() and not a.smoke else {}
    files=[Path('Main_test.py'),Path('Main_lite.py'),Path(__file__),*sorted(Path('TestModel').glob('*.py'))]
    for d in a.datasets:
        for f in ['edge.txt','group.txt']:
            path=Path('Database')/d/f
            if not path.is_file():raise SystemExit('Missing '+str(path))
            files.append(path)
    signature=digest([vars(a),SPACE,anchors,[(str(f),hashlib.sha256(f.read_bytes()).hexdigest()) for f in files]])
    manifest=out/'search_plan.json'
    if manifest.exists() and json.loads(manifest.read_text())['signature']!=signature:raise SystemExit('Plan changed; use a new --output directory')
    save(manifest,dict(signature=signature,settings=vars(a),space=SPACE))
    records={d:[] for d in a.datasets};seen=set();new=0
    def execute(d,params,epochs,stage):
        nonlocal new
        eid=digest([signature,d,params,epochs]);cache=out/'experiments'/(eid+'.json')
        if eid in seen:return
        if cache.exists():r=json.loads(cache.read_text())
        else:
            import shutil
            if shutil.disk_usage(out).free<2*1024**3:raise RuntimeError('Less than 2 GiB free')
            cmd=[sys.executable,'-u','Main_lite.py','--data',d,'--epochs',str(epochs),'--times',str(a.times),'--seed','42','--device',a.device,'--learning_rate','0.005','--weight_decay','0','--warmup_epochs',str(0 if a.smoke else 50),'--pre_iterations',str(2 if a.smoke else 100),'--stats_hidden','16','--print_interval','100']
            for k,v in params.items():cmd.extend(['--'+k,str(v)])
            log=out/'logs'/(eid+'.log');print(d,stage,epochs,params,flush=True)
            with log.open('w') as f:
                child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
                try:rc=child.wait()
                except BaseException:
                    os.killpg(child.pid,signal.SIGTERM);child.wait();raise
            if rc:raise RuntimeError('Training failed: '+str(log))
            matches=re.findall(r'^Saved:\s*(.+)$',log.read_text(errors='replace'),re.M)
            if not matches:raise RuntimeError('Missing Saved path: '+str(log))
            path=Path(matches[-1].strip()); raw=json.loads((path/'results.json').read_text()); runs=[]
            for i,x in enumerate(raw['runs']):
                m=x.get('metrics',x);runs.append(dict(seed=int(x.get('seed',42+i)),**{k:float(m[k]) for k in MET}))
            if len(runs)!=a.times or any(not math.isfinite(x[k]) for x in runs for k in MET):raise RuntimeError('Invalid metrics: '+str(path))
            cfg=json.loads((path/'config.json').read_text())
            if any(float(cfg[k])!=0 for k in ['lambda_reg','lambda_diff']) or cfg['diffusion_type']!='stats':raise RuntimeError('Not Lite: '+str(path))
            r=dict(dataset=d,params=params,epochs=epochs,stage=stage,runs=runs,result_path=str(path));save(cache,r);new+=1
        seen.add(eid);records[d].append(r)
        if new and new%25==0:summarize(out,records)
    def roundrobin(plans,stage):
        for i in range(max(map(len,plans.values()),default=0)):
            for d,ls in plans.items():
                if i<len(ls):execute(d,*ls[i],stage)
        summarize(out,records)
    plans={}
    for d in a.datasets:
        ls=[]
        for cat in ['overall','best_mean','replace_diff','with_diff','replace_diff_mean','with_diff_mean']:
            x=anchors.get(d,{}).get(cat,{})
            if x and all(k in x['params'] for k in SPACE):ls.append(({k:x['params'][k] for k in SPACE},int(x.get('training_config',{}).get('epochs',400))))
        plans[d]=ls
    roundrobin(plans,'anchor')
    roundrobin({d:[(x,2 if a.smoke else 400) for x in broad(random.Random('broad'+d),a.broad)] for d in a.datasets},'broad')
    plans={}
    for d in a.datasets:
        rng=random.Random('refine'+d);rs=records[d];pool=sorted(rs,key=rank,reverse=True)[:24]+sorted(rs,key=lambda r:peak(r)['PUR'],reverse=True)[:24];ls=[];used={digest(r['params']) for r in rs if r['epochs']==400}
        for _ in range(a.refine*100):
            if len(ls)>=a.refine or not pool:break
            x=dict(rng.choice(pool)['params'])
            for k in rng.sample(list(SPACE),rng.randint(1,3)):
                v=SPACE[k];j=min(range(len(v)),key=lambda j:abs(v[j]-x[k]));x[k]=rng.choice(v[max(0,j-2):j+3]) if rng.random()<.8 else rng.choice(v)
            h=digest(x)
            if h not in used:used.add(h);ls.append((x,400))
        plans[d]=ls
    roundrobin(plans,'refine')
    for budget,epochs,stage in [(a.long,800,'long'),(a.extra,1200,'extra_long')]:
        plans={}
        for d,rs in records.items():
            ls=[];used={digest(r['params']) for r in rs if r['epochs']==epochs};ranks=[sorted(rs,key=rank,reverse=True),sorted(rs,key=lambda r:peak(r)['PUR'],reverse=True)]
            for pair in zip(*ranks):
                for r in pair:
                    h=digest(r['params'])
                    if len(ls)<budget and h not in used:used.add(h);ls.append((r['params'],epochs))
            plans[d]=ls
        roundrobin(plans,stage)
    print('Completed:',sum(map(len,records.values())), 'configurations;',out,flush=True)
if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
