from pathlib import Path
import json,sys,hashlib,zipfile,shutil,tempfile,subprocess
import pyarrow.parquet as pq
sys.path.insert(0,'camera_ready_revision/phase_4')
from guard_training import guard
P=Path('private/phase5a')
R=Path(__file__).parent/'rtx4050'
plan=dict(seeds=[0,42,123],hashes={},cleared={},arms={
    'distilbert':dict(model='distilbert/distilbert-base-uncased',aux=0),
    't5':dict(model='google-t5/t5-small',aux=0),
    'joint_01':dict(model='distilbert/distilbert-base-uncased',aux=.1),
    'joint_03':dict(model='distilbert/distilbert-base-uncased',aux=.3)})
for s in ['train','val']:
    p=P/(s+'.parquet')
    guard([p])
    rows=pq.read_table(p).to_pylist()
    plan['hashes'][s]=hashlib.sha256(p.read_bytes()).hexdigest()
    plan['cleared'][s]=hashlib.sha256(json.dumps(sorted((r['id'],r['group_id']) for r in rows)).encode()).hexdigest()
(R/'plan.json').write_text(json.dumps(plan,indent=2))
files=['plan.json','run.py','setup.bat','train_seeds.bat','README.md']
out=P/'SentriFormer-RTX4050.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for name in files:z.write(R/name,name)
with tempfile.TemporaryDirectory(dir=P) as d:
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None and z.namelist()==files
        z.extractall(d)
    data=Path(d)/'data'
    data.mkdir()
    for s in ['train','val']:shutil.copyfile(P/(s+'.parquet'),data/(s+'.parquet'))
    subprocess.run([sys.executable,str(Path(d)/'run.py'),'verify'],check=True)
    (data/'train.parquet').write_bytes(b'invalid')
    test=subprocess.run([sys.executable,str(Path(d)/'run.py'),'verify'],capture_output=True)
    assert test.returncode and b'Wrong snapshot' in test.stderr
    print('Archive verified and modified data rejected')

