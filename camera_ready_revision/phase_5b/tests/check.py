import sys,tempfile
sys.path[:0]=['camera_ready_revision/phase_5b','camera_ready_revision/phase_5b/embeddings']
from csat_experiments.run import *
from multitask_learning.engine import combine
torch.manual_seed(42)
x=torch.randn(5,256)
y=torch.arange(5)
assert torch.equal(targets(y).sum(1),y.float())
for arm in ['E6','E7']:
    h=Head(arm)
    a,b=h(x)
    assert (b[:,:-1]>b[:,1:]).all()
    l=objective(a,b,y,arm,None,.5)
    l.backward()
    assert all(torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in h.parameters())
    assert torch.equal(decode(None,(targets(y)-.5)*100,1),y)
    if a is not None:
        assert torch.equal(decode(a,(targets(y)-.5)*100,0),y)
        assert torch.allclose(l,.5*(F.cross_entropy(a,y)+F.binary_cross_entropy_with_logits(b,targets(y))))
        assert torch.isfinite(objective(a*1000,b*1000,y,arm,None,.5))
for mode in ['M0','M2','M3']:
    p=torch.nn.Parameter(torch.ones(2));q=torch.nn.Parameter(torch.ones(1))
    for _ in range(2):
        g={'reply':[torch.tensor([-1.,0.]),torch.ones(1)],'csat':[torch.tensor([1.,0.]),None]}
        combine(g,[p,q],{id(p)},mode,random.Random(0))
    assert q.grad.item()==2 and p.grad[0]==(2 if mode=='M3' else 0)
pred=np.load(P/'preds.npz')
for seed in SEEDS:assert np.array_equal(pred['E1_'+str(seed)],pred['E2_0.00_'+str(seed)])
print('PASS ordinal targets, ordered thresholds, normalization, decoding, finite gradients, masking, PCGrad, accumulation, tau zero')

