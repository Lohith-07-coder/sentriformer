"""Contrast pre-deduplication survey ambiguity with the retained splits."""
from pathlib import Path
import csv,collections,re,json,sys
import pyarrow.parquet as pq
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from sentriformer.corpus.cleaner import clean_text,normalize_for_dedup
raw=collections.defaultdict(collections.Counter)
counts=collections.Counter()
with open('rawdata/archive (1)/Customer_support_data.csv',encoding='utf-8-sig',newline='') as f:
    for row in csv.DictReader(f):
        counts['rows']+=1
        t=clean_text(row['Customer Remarks'])
        if not t:counts['missing_remark']+=1
        if not row['CSAT Score']:counts['missing_score']+=1
        if t:raw[normalize_for_dedup(t)][row['CSAT Score']]+=1
counts['nonempty_normalized_keys']=len(raw)
counts['keys_with_different_scores']=sum(len(v)>1 for v in raw.values())
counts['keys_with_repeated_remarks']=sum(sum(v.values())>1 for v in raw.values())
scores={}
for s in ('train','val','test'):
    h=collections.Counter()
    for b in pq.ParquetFile('sentriformer/data/supervised/csat_'+s+'.parquet').iter_batches(2048):
        for row in b.to_pylist():
            h['rows']+=1
            h['out_of_range']+=int(row['csat_score'] not in range(1,6))
            h['rating_phrase_candidates']+=bool(re.search(r'\b(?:[1-5]|one|two|three|four|five)\s*[- ]?(?:stars?|/5|out of five)\b',row['text'],re.I))
            h['ambiguous_raw_key']+=int(len(raw[normalize_for_dedup(row['text'])])>1)
    scores[s]=dict(h)
d=dict(raw=dict(counts),retained=scores)
Path(__file__).with_name('csat_audit.json').write_text(json.dumps(d,indent=2))
print(d)
