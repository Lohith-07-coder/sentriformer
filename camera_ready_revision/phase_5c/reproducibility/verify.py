from pathlib import Path
import hashlib,json,re,sys,platform,importlib.metadata as md,collections,zipfile
import numpy as np,pyarrow.parquet as pq,pymupdf
sys.path[:0]=['camera_ready_revision/phase_4','private/phase5c/deps']
from guard_training import guard
from sample_frame import key
R=Path(__file__).resolve().parents[1];B=R.parent/'phase_5b';res=R/'results'
P=Path('private/phase5c')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
arch=read(B/'results/architecture.json')
ck=Path('sentriformer/wsp_runs/FINAL_T5a/sentriformer_t5a.pt')
tok=Path('sentriformer/tokenizer/sentritokenizer_v1/tokenizer.json')
assert sha(ck)==arch['sha256'] and sha(tok)==arch['tokenizer']
config=read(Path('sentriformer/checkpoints/config.json'))
config['num_categories']=read(Path('sentriformer/data/supervised/classification_labels.json'))['num_classes']
assert config==arch['config']
hashes=read(B/'configurations/schedule.json')['hashes']
assert all(sha(k)==v for k,v in hashes.items())
guard(list(map(Path,hashes)))
exc=Path('private/human_annotation/sentiment/excluded_from_training.json')
assert len(read(exc))==600 and sha(exc)==read(Path('private/phase5a/screen.json'))[2]
cv=np.load(P/'cv.npz')
rows=pq.read_table('private/phase5a/train.parquet').to_pylist()
for f in [lambda r:r['group_id'],lambda r:key(r['text'])]:
    h={}
    for r,i in zip(rows,cv['fold'],strict=True):
        assert h.setdefault(f(r),i)==i
assert set(cv['fold'])==set(range(1,6))
for k in ['minilm','cv']:
    runs=read(res/(k+'.json'))
    assert len(runs)==len({(r.get('fold'),r['arm'],r['seed']) for r in runs})==(63 if k=='minilm' else 60)
    assert {r['seed'] for r in runs}=={0,42,123}
paper=R.parent/'phase_4/manuscript'
s=(paper/'main.tex').read_text(encoding='utf8')
tables=list((paper/'tables').glob('*.tex'))
body=s+'\n'+'\n'.join(p.read_text(encoding='utf8') for p in tables)
cites={v.strip() for group in re.findall(r'\\cite\{([^}]+)\}',body) for v in group.split(',')}
refs=set(re.findall(r'@\w+\s*\{([^,]+),',(paper/'references.bib').read_text(encoding='utf8')))
assert cites==refs==set(read(paper.parent/'reference_checks.json')) and len(refs)==24
auth=lambda x:x[x.index(r'\author{'):x.index(r'\maketitle')].strip()
orig=Path('research_publications/SentriFormer_Paper/main.tex')
assert auth(s)==auth(orig.read_text(encoding='utf8'))
assert len(re.findall(r'\\begin\{equation\}',s))==3
labels=re.findall(r'\\label\{([^}]+)\}',body)
assert len(labels)==len(set(labels)) and set(re.findall(r'\\ref\{([^}]+)\}',body))<=set(labels)
doc=pymupdf.open(paper/'main.pdf')
assert len(doc)==8 and not any('??' in p.get_text() for p in doc)
stats=read(Path('research_publications/_runs/test_stats.json'))
assert [round(stats[k]['acc']*100,1) for k in ('category_len512','sentiment','csat','merged_taxonomy')]==[73.7,88.1,72.4,85.]
assert 31912-1747-1258==28907 and 479445-65198-29483-13==384751
assert 3184956+176586+177169==3538711
audit=dict(original_source=sha(orig),revision=sha(paper/'main.tex'),pdf=sha(paper/'main.pdf'),checks=read(paper.parent/'manuscript_checks.json'),authors_match=True,reference_keys=sorted(refs),equations=3,captions=re.findall(r'\\caption\{(.+)\}',body),tables={p.name:sha(p) for p in tables})
(res/'paper_audit.json').write_text(json.dumps(audit,indent=2))
bench={mode:read(res/(mode+'.json')) for mode in ['fp32_cpu','fp32_gpu','fp16_gpu','int8_cpu','onnx_cpu']}
assert all(set(r['latency'])=={'1','8','16','32'} for r in bench.values())
q=read(res/'qwen.json')
times={k:sum(r['seconds'] for r in read(res/(k+'.json')) if not r['arm'].startswith('E2')) for k in ['minilm','cv']}
times.update(qwen=sum(q[k]['seconds'] for k in ['routing','sentiment','reply']),sentri=q['sentri_seconds'],**{m:r['seconds'] for m,r in bench.items() if m.endswith('gpu')})
with zipfile.ZipFile('private/phase5b/Phase6-RTX4050.zip') as z:
    assert json.loads(z.read('schedule.json'))==read(B/'configurations/schedule.json')
    assert z.read('laptop.py')==(B/'configurations/laptop.py').read_bytes()
assert all(read(B/'results/recovery.json')[k] for k in ['completed_reload','changed_seed_rejected'])
environment={k:md.version(k) for k in ['torch','transformers','scikit-learn','numpy','pyarrow','onnx','onnxruntime','psutil','scipy','matplotlib','pymupdf']}
manifest=dict(platform=platform.system(),python=platform.python_version(),dependencies=environment,model=arch,datasets=hashes,exclusion_digest=sha(exc),qwen=q['digest'],seed_head=[0,42,123],fold_seed=486,bootstrap_seed=486,group_count=len(set(np.load(P/'clusters.npy'))),timed_seconds=times,timed_hours=sum(times.values())/3600,phase6_driver=sha(B/'configurations/laptop.py'),scripts={str(p.relative_to(R)):sha(p) for p in R.rglob('*.py')})
(res/'manifest.json').write_text(json.dumps(manifest,indent=2))
print('verified',times,manifest['timed_hours'])

