"""Recalculate Top-10 metrics without importing RecTools. Keep repeated test events."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import json,math,sys,hashlib
ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'runs'
OUT=ROOT/'analysis'
OUT.mkdir(exist_ok=True)
def split_for(run):
    meta=json.loads((RUNS/run/'status.json').read_text(encoding='utf8'))
    return ROOT/'upstream/data'/meta.get('dataset','beeradvocate_r')/meta.get('scheme','time_split')
SPLIT=split_for(sys.argv[1])
assert all(split_for(t)==SPLIT for t in sys.argv[1:])
train=pd.read_csv(SPLIT/'train.csv',usecols=['user_id','item_id'])
test=pd.read_csv(SPLIT/'holdout.csv',usecols=['user_id','item_id'])
truth=test.groupby('user_id').item_id.apply(list).to_dict()
items=set(train.item_id)
users=sorted(truth)
counts=train.groupby('user_id').size().to_dict()
discount=1/np.log2(2+np.arange(10))
def score(rec,labels):
    rank={i:r for r,i in enumerate(rec)}
    hit_ranks=[rank[i] for i in labels if i in rank]
    return [float(sum(discount[r] for r in hit_ranks)/discount[:len(labels)].sum()),
            len(hit_ranks)/len(labels),len(hit_ranks)/10,int(bool(hit_ranks))]
columns=['ndcg@10','recall@10','precision@10','hit_rate@10']
def metrics(tag):
    folder=RUNS/tag
    rec=pd.read_csv(folder/'top10.csv').sort_values(['user_id','rank'])
    assert not rec.duplicated(['user_id','item_id']).any()
    assert not len(rec.merge(train,on=['user_id','item_id']))
    missed=set(users)-set(rec.user_id)
    assert set(rec.user_id)<=set(users)
    assert set(users)-set(rec.user_id)==missed
    assert set(rec.item_id)<=items and len(rec)==10*(len(users)-len(missed))
    assert np.array_equal(rec['rank'].to_numpy(),np.tile(np.arange(1,11),len(users)-len(missed)))
    recos=rec.groupby('user_id').item_id.apply(list).to_dict()
    for u in missed: recos[u]=[]  # missing predictions count as zero, same denominator
    assert set(recos)==set(truth)
    scores=np.array([score(recos[u],truth[u]) for u in users])
    observed=dict(zip(columns,scores.mean(axis=0)))
    observed['coverage@10']=rec.item_id.nunique()/len(items)
    ref=pd.read_csv(folder/'results.csv').iloc[0]
    err={k:abs(ref[k]-v) for k,v in observed.items()}
    obj=dict(independent=observed,max_abs_error=max(err.values()),error_by_metric=err,users=len(users),
             recommendation_rows=len(rec),recommended_items=int(rec.item_id.nunique()),catalog_size=len(items),missing_reco_users=len(missed),
             target_rows=len(test),duplicate_events_included=int(test.duplicated().sum()),
             users_with_a_hit=int(scores[:,3].sum()))
    (folder/'metric_check.json').write_text(json.dumps(obj,indent=2),encoding='utf8')
    print(tag,obj,flush=True)
    assert obj['max_abs_error']<1e-10
    return scores,recos
if __name__=='__main__':
    results={t:metrics(t) for t in sys.argv[1:]}
