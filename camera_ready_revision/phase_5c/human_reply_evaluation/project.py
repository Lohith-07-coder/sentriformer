from pathlib import Path
import sys,secrets,random,re,hashlib
sys.path[:0]=['camera_ready_revision/phase_4b/label_studio','camera_ready_revision/phase_4']
from create_projects import API,D,read,write,check
from sample_frame import clean
TITLE='SentriFormer - Blinded Customer Reply Evaluation'
O=Path('private/phase5c')
def xml():
    items=['<View style="max-width:900px;margin:auto;padding:20px;color:#16334b"><Header value="Customer support · blind review" size="2"/><Header value="Customer context" size="4"/><Text name="context" value="$context"/><Text name="guide" value="1 poor · 2 weak · 3 adequate · 4 strong · 5 excellent. Judge each draft independently. Use Unable to verify for unsupported factual claims."/>']
    for i in range(5):
        items.append(f'<View style="padding:18px;margin:20px 0;background:#f0f6f8;border-left:4px solid #14796e"><Header value="Draft {chr(65+i)}" size="3"/><Text name="draft{i}" value="$reply{i}"/>')
        for name,title in [('help','Helpfulness'),('relevance','Contextual relevance'),('facts','Factual correctness'),('satisfaction','Expected customer satisfaction')]:
            opts=['1','2','3','4','5']+(['Unable to verify'] if name=='facts' else [])
            items.append(f'<Header value="{title}" size="5"/><Choices name="{name}{i}" toName="draft{i}" choice="single" required="true" showInline="true">'+''.join(f'<Choice value="{v}"/>' for v in opts)+'</Choices>')
        items.append(f'<Header value="Flag any concerns" size="5"/><Choices name="flags{i}" toName="draft{i}" choice="multiple" showInline="true"><Choice value="Hallucination"/><Choice value="Incorrect information"/><Choice value="Unsafe response"/></Choices><TextArea name="note{i}" toName="draft{i}" maxSubmissions="1" placeholder="Optional reasoning. Omit personal details."/></View>')
    return ''.join(items)+'</View>'
def prepare(api):
    projects=[p for p in api.all('projects/') if p['title']==TITLE]
    check(len(projects)<=1,'Ambiguous project')
    p=projects[0] if projects else api.call('projects/','POST',json=dict(title=TITLE,label_config=xml(),description='Independent reply comparison. Pending complete matched outputs and privacy review.',show_collab_predictions=False))
    check(p['label_config'].strip()==xml() and not p['show_collab_predictions'],'Interface drift')
    print('Reply project',p['id'],'tasks',len(api.tasks(p['id'])))
    return p['id']
def stage():
    from benchmark import sample
    _,rows=sample()
    q=read(O/'qwen.json')
    check(len(q['answers'])==100,'Qwen incomplete')
    vocab=set(Path('private/phase4/vocab.txt').read_text().split())
    keys={r['id']:c for r,c in zip(rows,q['contexts'],strict=True)}
    check(all(clean(r['context'],vocab)[:600]==keys[r['id']] for r in rows),'Context mismatch')
    write(O/'reply_inputs.json',keys)
    names=['sentri_phase6','t5_small']
    if not all((O/(n+'.json')).exists() for n in names):
        print('Waiting for Phase 6 and T5-small drafts');return
    outputs={n:read(O/(n+'.json')) for n in names}
    check(all(set(v)==set(keys) for v in outputs.values()),'Missing context')
    tasks=[];mapping={}
    for i,r in enumerate(rows):
        k=r['id'];ctx=keys[k]
        drafts=dict(original=q['sentri']['reply'][i],qwen=q['answers'][i]['reply']['value'],agent=r['response'])
        for n in names:
            row=outputs[n][k]
            check(row['context']==ctx,'Different context')
            drafts[n]=row['reply']
        order=list(drafts)
        random.SystemRandom().shuffle(order)
        sid=secrets.token_hex(10)
        mapping[sid]=dict(id=k,order=order)
        data=dict(sample_id=sid,context=ctx)
        for j,n in enumerate(order):
            text=clean(drafts[n],vocab)
            check(bool(text.replace('[removed]','').strip()) and not re.search(r'[@<>0-9]|https?:|qwen|sentriformer|t5.small',text,re.I),'Incomplete or unsafe draft')
            data['reply'+str(j)]=text
        tasks.append({'data':data})
    random.SystemRandom().shuffle(tasks)
    path=O/'reply_review.json'
    check(not path.exists(),'Review set already frozen')
    write(O/'reply_key.json',mapping);write(path,tasks)
    print('Inspect masked drafts locally before separate import')
def publish(api,pid):
    path=O/'reply_review.json'
    check(hashlib.sha256(path.read_bytes()).hexdigest()==sys.argv[2],'Review digest mismatch')
    tasks=read(path);mapping=read(O/'reply_key.json')
    check(len(tasks)==len(mapping)==100 and {x['data']['sample_id'] for x in tasks}==set(mapping),'Incomplete comparison')
    for task in tasks:
        d=task['data']
        check(set(d)=={'sample_id','context',*(f'reply{i}' for i in range(5))} and all(isinstance(v,str) and v.strip() for v in d.values()),'Incomplete draft')
    check(not api.tasks(pid),'Existing evaluation preserved')
    api.call(f'projects/{pid}/import','POST',json=tasks)
    uploaded=api.tasks(pid)
    check(len(uploaded)==100 and not any(t['total_predictions'] for t in uploaded),'Reconcile manually')
if __name__=='__main__':
    sys.path[:0]=['camera_ready_revision/phase_5c/qwen_baseline','camera_ready_revision/phase_5b/embeddings']
    api=API();pid=prepare(api)
    if '--stage' in sys.argv:stage()
    if '--import-reviewed' in sys.argv:publish(api,pid)


