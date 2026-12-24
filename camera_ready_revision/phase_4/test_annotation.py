"""Artificial fixture tests, never read or write study labels."""
from tempfile import TemporaryDirectory
from prepare_sentiment_annotation import book,LABELS
from validate_human_annotations import validate,read
from teacher_comparison import scores
from openpyxl import load_workbook
from pathlib import Path
import json,csv
import pyarrow.parquet as pq

with TemporaryDirectory() as tmp:
    d=Path(tmp)
    rows=[dict(sample_id=f'T{i}',text='=FORMULA()' if not i else 'Fixture '+str(i),stage='main',stratum='fixture',weight=1.) for i in range(6)]
    (d/'private_mapping.json').write_text(json.dumps(rows))
    paths=[]
    for j in range(3):
        p=d/f'{j}.xlsx';book(p,rows)
        w=load_workbook(p);s=w.active
        assert s['B2'].data_type=='s'
        for i in range(6):
            s[f'C{i+2}']=LABELS[(i+(j==2 and i==0))%5]
            s[f'D{i+2}']='High'
            s[f'E{i+2}']='Yes' if i==3 else 'No'
        w.save(p);paths.append(p)
    expected={r['sample_id']:r for r in rows}
    for cell,v in [('A2','T1'),('A2','bad'),('C2','bad'),('D2',None),('E2','Yes'),('B2','changed')]:
        w=load_workbook(p);w.active[cell]=v;w.save(d/'bad.xlsx')
        try:read(d/'bad.xlsx',expected)
        except ValueError:pass
        else:raise AssertionError(cell)
    checks=validate('main',paths,d/'one',root=d)
    assert checks['status']['pending']==3 and checks['pairs'][0]['cohen_kappa']==1
    w=load_workbook(d/'one/disagreements.xlsx')
    for i in range(2,5):
        w.active[f'C{i}']=LABELS[4 if i==4 else 0]
        w.active[f'D{i}']='High';w.active[f'E{i}']='No';w.active[f'F{i}']='fixture'
    w.save(d/'resolved.xlsx')
    check=validate('main',paths,d/'two',d/'resolved.xlsx',root=d)
    assert check['status']=={'included':5,'excluded':1}
    gold=pq.read_table(d/'two/sentiment_gold_evaluation.parquet').to_pylist()
    assert scores(gold,[r['label'] for r in gold])['sample']['accuracy']==1
    assert scores(gold,['Positive']*5,True)['n']==4
    print('PASS: invalid IDs, duplicates, incomplete ratings, labels, ambiguity, altered text, agreement, adjudication, gold export and scoring')

    # Round-trip a CSV and exercise the holdout gate without private records.
    csv_path=d/'received.csv'
    source=load_workbook(paths[0]).active
    with csv_path.open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f)
        writer.writerows([r[:7] for r in source.values])
    assert read(csv_path,expected)==read(paths[0],expected)
    from guard_training import guard
    from sample_frame import key
    import pyarrow as pa
    block=d/'holdout.json'
    block.write_text(json.dumps([dict(id=str(i),group_id='G'+str(i),key=key('held '+str(i)).hex()) for i in range(600)]))
    for i,g,t in [('1','other','safe'),('new','G2','safe'),('new','other','held 3')]:
        pq.write_table(pa.table(dict(id=[i],group_id=[g],text=[t])),d/'trial.parquet')
        try:guard([d/'trial.parquet'],block)
        except ValueError:pass
        else:raise AssertionError('holdout allowed')
    print('PASS: CSV returns and three holdout rejection modes')
