"""Full, versioned private snapshots. Manual fallback expects the native JSON format."""
import argparse,csv,datetime,os,shutil
from local import D,SOURCE,read,write
from create_projects import API,TITLES
from validate_annotations import validate,counts
E=D/'exports'
def fetch(manual=None):
    ids=read(D/'projects.json')
    if not manual:api=API()
    groups={};raw={}
    for stage in ('pilot','main'):
        if manual:
            raw[stage]=read(manual/('pilot.json' if stage=='pilot' else 'main.json'))
        else:
            project=api.call(f'projects/{ids[stage]}/')
            if project['title']!=TITLES[stage] or project.get('show_collab_predictions'):raise ValueError('Project settings changed')
            raw[stage]=api.tasks(ids[stage])
        groups[stage]=validate(raw[stage],read(D/stage/'tasks.json'))
    return groups,raw
def csvfile(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:"'"+v if isinstance(v,str) and v.lstrip().startswith(('=','@','+','-')) else v for k,v in row.items()})
def progress(groups):
    result={s:counts(v) for s,v in groups.items()}
    for s,v in result.items():print(s,' | '.join(f'{k}: {n}' for k,n in v.items()))
    return result
def export(manual=None):
    groups,raw=fetch(manual)
    result=progress(groups)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    dest=E/'history'/stamp;dest.mkdir(parents=True)
    write(dest/'raw.json',raw)
    for stage,rows in groups.items():
        write(dest/(stage+'_annotations.json'),rows)
        csvfile(dest/(stage+'_annotations.csv'),rows,rows[0].keys())
    for name,labels in [('ambiguous',['Ambiguous']),('excluded',['Unusable'])]:
        rows=[dict(stage=k,**r) for k,v in groups.items() for r in v if r['status']=='completed' and r['label'] in labels]
        csvfile(dest/(name+'_records.csv'),rows,['stage',*groups['main'][0].keys()])
    write(dest/'annotation_progress.json',result)
    if not result['main']['remaining']:
        import pyarrow as pa,pyarrow.parquet as pq
        study={r['sample_id']:r for r in read(SOURCE/'private_mapping.json') if r['stage']=='main'}
        gold=[]
        for row in groups['main']:
            if row['label'] in ('Ambiguous','Unusable'):continue
            r=study[row['sample_id']]
            gold.append(dict(sample_id=row['sample_id'],text=r['text'],label=row['label'],weight=r['weight'],stratum=r['stratum'],stage='main'))
        if gold:pq.write_table(pa.Table.from_pylist(gold),dest/'sentiment_human_gold.parquet')
    for p in dest.iterdir():
        if p.name=='raw.json':continue
        tmp=E/(p.name+'.tmp');shutil.copyfile(p,tmp);tmp.replace(E/p.name)
    write(E/'latest.json',dict(snapshot=stamp,gold=(dest/'sentiment_human_gold.parquet').exists()))
    print('Saved private snapshot',stamp)
if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--manual',type=Path)
    export(p.parse_args().manual)
