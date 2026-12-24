"""Validate an extracted Phase 6 return. Never execute returned code."""
from pathlib import Path
import hashlib,json,math,re,sys,statistics,tempfile,os
from collections import defaultdict
R=Path(__file__).resolve().parents[1]
B=R.parent/'phase_5b'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
plan=read(B/'configurations/schedule.json')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def spec():
    out={}
    for seed in plan['seeds']:
        for m in plan['modes']:
            for t in (['routing','csat','reply'] if m=='M4' else [None]):
                out[f'{m}-{t}-{seed}']=(m,t,seed)
        for t in ['routing','csat','reply']:out[f'hf-{t}-{seed}']=('hf',t,seed)
    return out
def parse(folder):
    if read(folder/'schedule.json')!=plan:raise ValueError('Schedule or dataset hash mismatch')
    if sha(folder/'laptop.py')!=sha(B/'configurations/laptop.py'):raise ValueError('Driver mismatch')
    meta=read(folder/'verified.json')
    required=['laptop.py','camera_ready_revision/phase_5b/multitask_learning/engine.py','camera_ready_revision/phase_5b/embeddings/core.py','sentriformer/checkpoints/config.json','sentriformer/tokenizer/sentritokenizer_v1/tokenizer.json','sentriformer/wsp_runs/FINAL_T5a/sentriformer_t5a.pt']
    if meta['observed']!=plan['hashes'] or meta['files']!={name:sha(B/'configurations/laptop.py' if name=='laptop.py' else R.parents[1]/name) for name in required}:
        raise ValueError('Observed dataset, driver or model mismatch')
    rows=read(folder/'aggregate.json')
    allowed=spec();seen=set();out=[];revs={}
    for r in rows:
        m=r.get('mode','hf');t=r.get('specialist',r.get('task'));seed=r['seed']
        tag=f'{m}-{t}-{seed}'
        if tag not in allowed or tag in seen:raise ValueError('Unknown or duplicate experiment')
        seen.add(tag)
        if m=='hf':
            rev=r['revision']
            if not re.fullmatch('[a-f0-9]{40}',rev) or rev!=revs.setdefault('T5' if t=='reply' else 'DistilBERT',rev):raise ValueError('Model revision mismatch')
        for task in ([t] if t else ['routing','csat','reply']):
            metric='token_nll' if task=='reply' else 'macro_f1'
            v=(r if m=='hf' else r[task])[metric]
            if not isinstance(v,(float,int)) or not math.isfinite(v) or v<0 or (metric=='macro_f1' and v>1):raise ValueError('Metric invalid')
            out.append(dict(id=tag,seed=seed,method=m,task=task,metric=metric,value=v))
    return out,sorted(set(allowed)-seen)
def integrate(folder,dest):
    rows,missing=parse(folder)
    if not rows:raise ValueError('No metrics')
    fingerprint=sha(folder/'aggregate.json')
    target=dest/fingerprint
    if target.exists():raise ValueError('Already imported')
    old={}
    for p in dest.glob('*/evidence.json'):
        for r in read(p)['records']:old[r['id'],r['task']]=r
    for r in rows:
        k=(r['id'],r['task'])
        if k in old and old[k]!=r:raise ValueError('Conflicting result')
        old[k]=r
    missing=sorted(set(spec())-{r['id'] for r in old.values()})
    groups=defaultdict(list)
    for r in old.values():groups[r['task'],r['method']].append(r['value'])
    target.mkdir(parents=True)
    os.environ['MPLCONFIGDIR']=str(dest/'mpl')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(10,3.6),layout='constrained')
    lines=['# Phase 6 evidence · review required','',f'{len(missing)} missing IDs. Supplied schedule matches the registered hashes. Run provenance still needs independent confirmation.','', '| Task | Method | Seeds | Mean | SD |','|---|---|---:|---:|---:|']
    for ax,task in zip(axes,['routing','csat','reply']):
        names=[];means=[];errors=[]
        for (k,m),v in sorted(groups.items()):
            if k!=task:continue
            names.append(m);means.append(statistics.mean(v));errors.append(statistics.stdev(v) if len(v)>1 else 0.)
            lines.append(f'| {task} | {m} | {len(v)} | {means[-1]:.4f} | '+(f'{errors[-1]:.4f}' if len(v)>1 else '—')+' |')
        ax.bar(names,means,yerr=errors,color='#186774')
        ax.set_title(task+' · '+('NLL*' if task=='reply' else 'macro F1'))
    lines+=['','* NLL is tokenizer-specific. No cross-tokenizer quality ranking.','',*missing]
    fig.savefig(target/'comparison.pdf');fig.savefig(target/'comparison.png',dpi=180);plt.close(fig)
    (target/'reviewer_evidence.md').write_text('\n'.join(lines),encoding='utf8')
    (target/'evidence.json').write_text(json.dumps(dict(records=rows,missing=missing,digest=fingerprint),indent=2))
    print(len(rows),'metrics;',len(missing),'missing experiment IDs')
if __name__=='__main__':
    if sys.argv[1]=='--fixture':
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp);dest=f/'isolated'
            (f/'schedule.json').write_text(json.dumps(plan))
            (f/'laptop.py').write_bytes((B/'configurations/laptop.py').read_bytes())
            from return_bundle import bundle
            required=['camera_ready_revision/phase_5b/multitask_learning/engine.py','camera_ready_revision/phase_5b/embeddings/core.py','sentriformer/checkpoints/config.json','sentriformer/tokenizer/sentritokenizer_v1/tokenizer.json','sentriformer/wsp_runs/FINAL_T5a/sentriformer_t5a.pt']
            (f/'verified.json').write_text(json.dumps(dict(observed=plan['hashes'],files={'laptop.py':sha(f/'laptop.py'),**{n:sha(R.parents[1]/n) for n in required}})))
            r=dict(mode='M4',specialist='csat',seed=0,csat=dict(macro_f1=.5))
            (f/'aggregate.json').write_text(json.dumps([r]))
            integrate(f,dest)
            for variant in [[r],[r,r],[dict(r,seed=99)]]:
                (f/'aggregate.json').write_text(json.dumps(variant))
                try:integrate(f,dest)
                except ValueError:continue
                raise AssertionError('Bad input accepted')
            (f/'schedule.json').write_text('{}')
            try:parse(f)
            except ValueError:print('Fixtures passed')
            else:raise AssertionError()
    else:
        import zipfile
        src=Path(sys.argv[1])
        if src.is_dir():integrate(src,R/'results/phase6')
        else:
            with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(src) as z:
                if sorted(z.namelist())!=sorted(['verified.json','schedule.json','aggregate.json','laptop.py']):raise ValueError('Unexpected return contents')
                for name in z.namelist():
                    if z.getinfo(name).file_size>5000000:raise ValueError('Oversized result')
                    (Path(tmp)/name).write_bytes(z.read(name))
                integrate(Path(tmp),R/'results/phase6')

