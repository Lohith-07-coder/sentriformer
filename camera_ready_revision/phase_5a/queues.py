import csv,json,math,random,statistics,sys,re,datetime
from collections import Counter
from screen import fingerprint
sys.path.insert(0,'camera_ready_revision/phase_4b/label_studio')
from create_projects import API,D,read,write,check,base
from local import SOURCE
from validate_annotations import validate
from convert_tasks import convert
from pathlib import Path
O=Path('private/phase5a')
E=D/'ensemble'
def csvrows(name):
    with (E/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def tasks(rows):return {x['data']['sample_id']:x['data']['text'] for x in rows}
def verify():
    convert()
    check(read(O/'screen.json')==fingerprint(),'Run screen.py first')
    manifest=read(SOURCE/'sampling_manifest.json')
    m={r['sample_id']:r for r in read(SOURCE/'private_mapping.json') if r['stage']=='main'}
    blind=read(E/'A_blind_proposal.json')
    sample=tasks(blind)
    design={r['sample_id']:r for r in csvrows('sampling_design_150')}
    check(len(blind)==len(sample)==150 and set(design)==set(sample),'Unexpected IDs')
    check(all(x=={'data':{'sample_id':x['data']['sample_id'],'text':m[x['data']['sample_id']]['text']}} for x in blind),'Unblinded data')
    h=Counter(m[k]['stratum'] for k in sample)
    sources=Counter(m[k]['source'] for k in sample)
    check(sources==dict(cfpb=96,twcs=44,customer_support=10) and len(h)==20 and set(h)==set(manifest['population']),'Coverage')
    weights=[]
    for k in sample:
        r=m[k];s=r['stratum'];N=manifest['population'][s];n=manifest['allocations']['main'][s]
        w=N/h[s]
        check(math.isclose(r['probability'],n/N) and math.isclose(r['weight'],N/n) and math.isclose(w,float(design[k]['weight'])) and design[k]['stratum']==s,'Weights')
        weights.append(w)
    neff=sum(weights)**2/sum(x*x for x in weights)
    check(round(98/math.sqrt(neff),2)==9.31 and round(sum(weights))==82094,'Margin')
    print(sources,len(h),neff,98/math.sqrt(neff))
    train=read(D/'training/assisted/benchmark.json')['rows']
    result={'reduced':blind}
    used=set()
    for name,src,n in [('difficult','B_difficult',59),('audit','C_random_audit',10)]:
        selected=csvrows(src)
        if name=='audit':
            expected=random.Random(486).sample(sorted(csvrows('high_confidence_predictions'),key=lambda x:x['sample_id']),10)
            check(selected==expected,'Audit sample drift')
            random.Random(54).shuffle(selected)
        check(len(selected)==n,'Queue size')
        result[name]=[]
        for r in selected:
            k=r['sample_id']
            t=train[int(k[5:])]
            check(t['split']=='train' and k not in used and (r['silver']=='True')==(name=='audit') and not re.search(r'\d|@|https?://|www\.|[<>]',t['text'],re.I),'Review overlap or privacy')
            used.add(k)
            result[name].append(dict(data=dict(sample_id=k,text=t['text'])))
    check(len({t['data']['text'] for rows in result.values() for t in rows})==219,'Duplicate prompts')
    write(O/'queues.json',result)
    return result
titles={'reduced':'SentriFormer - Reduced Blind Evaluation 150','difficult':'SentriFormer - Difficult Training Review 59','audit':'SentriFormer - Blind Silver Quality Audit 10'}
def dashboard(create=False):
    api=API()
    original=read(D/'projects.json')
    project=read(O/'projects.json') if (O/'projects.json').exists() else {}
    data=verify() if create else read(O/'queues.json')
    if create:
        for name in titles:
            project[name]=api.ensure(name,titles[name],data[name])
        write(O/'projects.json',project)
    project['pilot']=original['pilot']
    data['pilot']=read(D/'pilot/tasks.json')
    progress=[]
    completed=set()
    for name in ['pilot','reduced','difficult','audit']:
        pid=project[name]
        rows=validate(api.tasks(pid),data[name])
        done={r['sample_id'] for r in rows if r['status']=='completed'}
        check(not completed.intersection(done),'Duplicate')
        completed.update(done)
        progress.append((name,pid,len(done),len(rows)))
    main=validate(api.tasks(original['main']),read(D/'main/tasks.json'))
    clash=tasks(data['reduced']).keys() & {r['sample_id'] for r in main if r['status']=='completed'}
    other={t['data']['sample_id'] for t in api.tasks(original['training']) if t['is_labeled']}
    duplicate=len(clash)+len(other & (tasks(data['audit']).keys()|tasks(data['difficult']).keys()))
    total=sum(t for _,_,_,t in progress)
    pending=total-len(completed)
    print(progress,'pending',pending,'prior exposures',duplicate)
    now=datetime.datetime.now().strftime('%Y-%m-%d %H:%M')
    html=f"""<!doctype html><meta charset="utf-8"><title>SentriFormer review</title>
    <style>body{{max-width:820px;margin:8% auto;font:18px Segoe UI;color:#173652}}table{{width:100%;text-align:left}}td,th{{padding:14px;border-bottom:1px solid #ccc}}progress{{accent-color:teal;width:100%}}</style>
    <h1>SentriFormer · Human review</h1><p>{now} · Refresh with progress.bat</p>
    <progress value="{len(completed)}" max="{total}"></progress>
    <h2>{pending} remaining · {100*len(completed)/total:.1f}% complete</h2>
    <p>{pending/3:.0f}–{pending*2/3:.0f} minutes at 20–40 seconds each. Excludes breaks and delayed repeat.</p>
    <table><tr><th>Queue<th>Done<th>Left<th>Complete"""
    for name,pid,n,t in progress:
        html+=f'<tr><td><a href="{base()}/projects/{pid}/data">{name.title()}</a><td>{n}/{t}<td>{t-n}<td>{100*n/t:.1f}%'
    html+=f'</table><p>Prior overlapping submissions: {duplicate}. Exclude prior exposures from independent analyses. Original main and training projects are excluded from totals.</p>'
    (O/'dashboard.html').write_text(html,encoding='utf8')
if __name__=='__main__':dashboard('--create' in sys.argv)
