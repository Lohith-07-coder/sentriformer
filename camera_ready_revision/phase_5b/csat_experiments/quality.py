from pathlib import Path
import json,sys,csv,collections,datetime,itertools
sys.path.insert(0,'.')
from sentriformer.corpus.cleaner import clean_text,normalize_for_dedup as norm
import pyarrow.parquet as pq
from rapidfuzz import fuzz,process
raw=collections.defaultdict(list)
with open('rawdata/archive (1)/Customer_support_data.csv',encoding='utf-8-sig',newline='') as f:
    for r in csv.DictReader(f):
        t=clean_text(r['Customer Remarks'])
        if t and r['CSAT Score']:raw[norm(t)].append(r)
train=pq.read_table('sentriformer/data/supervised/csat_train.parquet').to_pylist()
kept={r['id'] for r in pq.read_table('private/phase5a/train.parquet').to_pylist()}
removed=[r for r in train if r['id'] not in kept]
keys={norm(r['text']) for r in removed}
assert len(removed)==258 and all(len({v['CSAT Score'] for v in raw[k]})>1 for k in keys)
when=collections.Counter()
for k in keys:
    for r in raw[k]:
        try:
            survey=datetime.datetime.strptime(r['Survey_response_Date'].strip(),'%d-%b-%y').date()
            answer=datetime.datetime.strptime(r['issue_responded'].strip(),'%d-%m-%Y %H:%M').date()
            when['same day' if survey==answer else 'later' if survey>answer else 'earlier']+=1
        except ValueError:when['unknown']+=1
others=[norm(r['text']) for r in train if r['id'] in kept]
results=dict(removed=len(removed),distinct_keys=len(keys),retained_candidate_rating=collections.Counter(r['csat_score'] for r in removed),
  raw_ratings=collections.Counter(v['CSAT Score'] for k in keys for v in raw[k]),
  involving_two=sum(any(v['CSAT Score']=='2' for v in raw[k]) for k in keys),
  literal_conflict=sum(any(len({r['CSAT Score'] for r in raw[k] if r['Customer Remarks']==v['Customer Remarks']})>1 for v in raw[k]) for k in keys),
  near_retained=sum(bool(process.extractOne(k,others,scorer=fuzz.ratio,score_cutoff=92)) for k in keys),
  cross_category=sum(len({r['category'] for r in raw[k]})>1 for k in keys),
  survey_relative_to_response=when)
print(results)
Path(__file__).with_name('quality.json').write_text(json.dumps(results,indent=2))

