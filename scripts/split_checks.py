"""Audit published Table 1 statistics and boundaries in the released split files."""
from pathlib import Path
import hashlib, json, csv
import numpy as np
import pandas as pd
root = Path(__file__).resolve().parents[1]
source = root/'upstream/data'
audit = root/'data_audit'
ref = {
    'beeradvocate_r': (22679,22264,1498969,66.1,60),
    'kion_r': (606743,10266,5109907,8.4,14),
    'ml_20m': (138493,26744,20000263,144.4,60)
}
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def pairs(df):
    u = df.user_id.to_numpy(dtype='int64')
    i = df.item_id.to_numpy(dtype='int64')
    assert u.min()>=0 and i.min()>=0 and i.max()<2**32 and u.max()<2**31
    return u * (2**32) + i

def check(dataset, scheme):
    folder=source/dataset/scheme
    base='audit' if dataset=='beeradvocate_r' else f'{dataset}_{scheme}'
    hashed=json.loads((audit/(base+'.json')).read_text(encoding='utf-8-sig'))
    stats=pd.read_csv(folder.parent/'statistics.csv').iloc[0]
    for part in ('train','holdout'):
        assert digest(folder/f'{part}.csv')==hashed[part]['sha256']
    cols=['user_id','item_id','datetime']
    te=pd.read_csv(folder/'holdout.csv',usecols=cols)
    te['datetime']=pd.to_datetime(te['datetime'],format='mixed')
    assert not te.isna().any().any()
    tests=np.unique(pairs(te))
    items=set()
    last=None
    overlap=0
    minimum=None
    count=0
    for tr in pd.read_csv(folder/'train.csv',usecols=cols,chunksize=500000):
        tr['datetime']=pd.to_datetime(tr['datetime'],format='mixed')
        assert not tr.isna().any().any()
        items.update(tr.item_id.unique())
        val=tr.datetime.min()
        minimum=val if minimum is None else min(minimum,val)
        tmp=tr.groupby('user_id',sort=False).datetime.max()
        last=tmp if last is None else pd.concat([last,tmp]).groupby(level=0,sort=False).max()
        overlap+=int(np.isin(pairs(tr),tests,kind='sort').sum())
        count+=len(tr)
    assert count==hashed['train']['rows']==stats[f'{scheme}_n_train_interactions']
    assert len(te)==hashed['holdout']['rows']==stats[f'{scheme}_n_holdout_interactions']
    train_max=te.user_id.map(last)
    row=dict(dataset=dataset,scheme=scheme,train_rows=count,train_users=len(last),
          train_items=len(items),test_rows=len(te),test_users=int(te.user_id.nunique()),
          test_items=int(te.item_id.nunique()),train_min=str(minimum),train_max=str(last.max()),
          test_min=str(te.datetime.min()),test_max=str(te.datetime.max()),
          test_repeated_pairs=len(te)-len(tests),seen_train_rows=overlap,
          cold_user_rows=int(train_max.isna().sum()),cold_item_rows=int((~te.item_id.isin(items)).sum()),
          prior_to_user_last_train=int((te.datetime<train_max).sum()),tied_with_user_last_train=int((te.datetime==train_max).sum()))
    assert row['prior_to_user_last_train']==row['cold_item_rows']==row['cold_user_rows']==0,row
    if scheme=='time_split':
        u,i,n,avg,days=ref[dataset]
        assert (stats.n_users,stats.n_items,stats.n_interactions,round(stats.avg_length,1))==(u,i,n,avg)
        assert round(n/u,1)==avg
        assert last.max()<te.datetime.min()
        boundary=pd.Timestamp(stats.max_date).normalize()-pd.Timedelta(days=days-1)
        row.update(table1_users=u,table1_items=i,table1_events=n,table1_mean=avg,window_days=days,
                   first_test_calendar_day=str(boundary.date()),difference_from_unsplit=n-count-len(te))
        assert last.max()<boundary<=te.datetime.min(),row
    else:
        assert len(te)==te.user_id.nunique()
    print(dataset,scheme,overlap,row['tied_with_user_last_train'],row.get('difference_from_unsplit'),flush=True)
    return row

if __name__=='__main__':
    result=[check(d,'time_split') for d in ref]
    result.extend(check(d,'leave_one_out') for d in ['s3_beauty','s3_sports','s3_toys','ml_1m','ml_20m'])
    (root/'analysis').mkdir(exist_ok=True)
    with (root/'analysis'/'split_checks.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
