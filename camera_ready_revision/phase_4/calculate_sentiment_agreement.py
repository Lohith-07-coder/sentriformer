"""Nominal agreement for three complete, independent ratings per record."""
from collections import Counter
from itertools import combinations

def agreement(ratings):
    n=len(ratings)
    if not n or any(len(row)!=3 for row in ratings):raise ValueError("Need three raters")
    def adjust(observed,expected):
        return (observed-expected)/(1-expected) if expected<1 else None
    pairs=[]
    for a,b in combinations(range(3),2):
        x=Counter(row[a] for row in ratings);y=Counter(row[b] for row in ratings)
        po=sum(row[a]==row[b] for row in ratings)/n
        pe=sum(x[k]*y[k] for k in x)/n**2
        pairs.append(dict(pair='ABC'[a]+'ABC'[b],raw=po,cohen_kappa=adjust(po,pe)))
    totals=Counter(v for row in ratings for v in row)
    observed=sum(p['raw'] for p in pairs)/3
    expected=sum((v/(n*3))**2 for v in totals.values())
    de=(1-expected)*(3*n)/(3*n-1)
    return dict(n=n,unanimous=sum(len(set(r))==1 for r in ratings)/n,raw_pairwise=observed,
        fleiss_kappa=adjust(observed,expected),nominal_alpha=1-(1-observed)/de if de>0 else None,pairs=pairs)
