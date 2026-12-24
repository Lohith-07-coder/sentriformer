import os,sys,time,ctypes
os.environ.update(OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',OMP_NUM_THREADS='2')
sys.path[:0]=['camera_ready_revision/phase_5b/embeddings','camera_ready_revision/phase_5b']
from core import *
from csat_experiments.run import metrics
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
def peak():
    class Mem(ctypes.Structure):
        _fields_=[('cb',ctypes.c_uint32),('faults',ctypes.c_uint32),('peak',ctypes.c_size_t),('other',ctypes.c_size_t*7)]
    m=Mem()
    assert ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(m),ctypes.sizeof(m))
    return m.peak/2**20
for task,k in [('csat',5),('routing',33)]:
    start=time.perf_counter()
    def dataset(s):
        path=data(task,s)
        guard([path])
        rows=pq.read_table(path).to_pylist()
        return [r['text'] for r in rows],np.array([r['label'] if k==33 else r['csat_score']-1 for r in rows])
    txt,y=dataset('train');val,v=dataset('val')
    # Bound bigram vocabulary discovery on long narratives.
    vector=TfidfVectorizer(ngram_range=(1,2) if k==5 else (1,1),min_df=2,max_features=50000,sublinear_tf=True,dtype=np.float32)
    x=vector.fit_transform(txt);z=vector.transform(val)
    clf=LogisticRegression(solver='saga',C=1.,max_iter=150,tol=.001,random_state=486).fit(x,y)
    p=clf.predict(z)
    result=dict(task=task,n_train=len(y),n_val=len(v),seconds=time.perf_counter()-start,peak_process_MiB=peak(),vocab=len(vector.vocabulary_),iterations=int(clf.n_iter_.max()),**metrics(v,p,k))
    np.save(P/(task+'_LR.npy'),p)
    save(R/'results'/(task+'_LR.json'),result)
    print(task,result['accuracy'],result['macro_f1'],result['seconds'])


