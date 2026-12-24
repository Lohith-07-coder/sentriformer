"""Build a private holdout frame without consulting model or sentiment outputs."""
import re,json,hashlib,random,collections
from pathlib import Path
import pyarrow.parquet as pq
import pyarrow as pa
from rapidfuzz import fuzz
D=Path('private/phase4')
def norm(t):
    return re.sub('[^a-z0-9]+',' ',re.sub(r'@\w+|https?://\S+',' ',t.lower())).strip()
def key(t):return hashlib.blake2b(norm(t).encode(),digest_size=16).digest()
def read(s,cols):
    for b in pq.ParquetFile('sentriformer/data/'+s+'.parquet').iter_batches(4096,columns=cols):
        yield from b.to_pylist()
def clean(t,allowed):
    t=re.sub(r'https?://\S+|www\.\S+|\S*@\S+|#\S+|\b\S*\d\S*|\b[xX]{2,}\b|[^\s]+\.(?:com|org|net|in)\b',' [removed] ',t)
    t=re.sub(r'(?i)\b(?:my name is|my address is|my number is|signed by|sincerely|regards|my email is|contact me at|i live in)\b[^.!?\n]*',' [removed] ',t)
    def replace(m):
        w=m[0]
        return w if w.lower() in allowed and (w.islower() or w.upper()=='I' or m.start()==0 or w.isupper() and len(w)>4) else '[removed]'
    t=re.sub(r"[a-zA-Z]+(?:'[a-zA-Z]+)?",replace,t)
    t=re.sub(r"[^a-zA-Z\s!?.,'’\[\]😡😠😞😢😊😍🙂🙄😒👍👎😭😂🙏❤💔]+"," ",t)
    t=re.sub(r'(?:\s*\[removed\]\s*)+',' [removed] ',t)
    return ' '.join(t.split()).strip(' .,')
if __name__=='__main__':
    pool=[];vocab=collections.Counter();orig=collections.Counter()
    for r in read('test',['id','group_id','source','text','metadata']):
        src=r['source']; orig[src]+=1
        if src=='bitext':continue
        meta=json.loads(r.pop('metadata'))
        if src=='twcs' and meta['turn_index']!=1:continue
        if not 25<=len(r['text'])<=1250:continue
        r['category']=meta.get('product') or meta.get('category') or meta.get('brand')
        r['key']=key(r['text'])
        pool.append(r)
        vocab.update(set(re.findall(r"[a-z]+(?:'[a-z]+)?",r['text'])))
    allowed={w for w,n in vocab.items() if n>=100 and len(w)>1}|{'i','a'}
    allowed-=set('name username address street avenue city email phone ssn gmail number birth dob zip apartment sincerely regards signature california texas india london new york john david smith mike james paul mary bankofamerica'.split())
    (D/'vocab.txt').write_text(' '.join(sorted(allowed)))
    available={r['key'] for r in pool}
    for s in ['val','train']:
        for b in pq.ParquetFile('sentriformer/data/'+s+'.parquet').iter_batches(8192,columns=['text','response']):
            for col in b.columns:
                for t in col.to_pylist():
                    if t:available.discard(key(t))
        print(s,len(available))
    random.Random(486).shuffle(pool)
    seen=set();groups=set();eligible=[];blocks=collections.defaultdict(list)
    for r in pool:
        if r['key'] not in available or r['group_id'] in groups:continue
        text=clean(r['text'],allowed)
        words=re.findall('[a-zA-Z]+',text)
        if len(words)<5 or text.count('[removed]')>len(words)*.22:continue
        n=norm(text.replace('[removed]',''))
        if not n or n in seen or any(fuzz.ratio(n,x)>92 for x in blocks[n[:16]]):continue
        blocks[n[:16]].append(n);seen.add(n);groups.add(r['group_id']);available.discard(r['key'])
        r['length']=len(r['text'])
        r['text']=text;r['key']=r['key'].hex()
        style='mixed' if re.search(r'\b(but|however|although|yet)\b',n) else 'question' if '?' in text else 'other'
        r['stratum']=r['source']+'_'+('short' if r['length']<100 else 'medium' if r['length']<350 else 'long')+'_'+style
        eligible.append(r)
    print(orig,collections.Counter(r['stratum'] for r in eligible))
    pq.write_table(pa.Table.from_pylist(eligible),D/'frame.parquet')
    (D/'population.json').write_text(json.dumps(dict(test=orig,screened=len(pool),eligible=len(eligible))))
