"""Fresh process: check saved local checkpoint -> Top-10 -> metric parity."""
import os, sys, json, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'upstream'))
os.chdir(ROOT/'upstream')
from src.utils import setup_deterministic
from rectools.models import SASRecModel, BERT4RecModel
from rectools.dataset import Dataset
from rectools.metrics import calc_metrics
from src.val_schemes.time_split import METRICS
import pandas as pd
import numpy as np
import torch
alternate='--author-batch' in sys.argv[1:]
for run in [r for r in sys.argv[1:] if r!='--author-batch']:
    dest=ROOT/'runs'/run
    meta=json.loads((dest/'status.json').read_text(encoding='utf8'))
    path = Path('data') / meta.get('dataset','beeradvocate_r') / meta.get('scheme','time_split')
    train = pd.read_csv(path/'train.csv')
    dataset = Dataset.construct(train)
    setup_deterministic(meta['seed'])
    ckpt=ROOT/meta['checkpoint']
    cls = BERT4RecModel if meta['model']=='BERT4Rec' or (meta.get('archived') and meta['model'] in ('NextAction','AllAction')) else SASRecModel
    if meta['model']=='LogQ':
        # The author module computes frequencies during construction, including on reload.
        # RecTools restores item IDs only, so recover the original split before that call.
        from unittest.mock import patch
        from src.models.transformers.negative_sampler.mixed import LogQLightningModule
        get_probs = LogQLightningModule._calc_sampling_probs
        def rebuild_probs(module):
            prep = module.data_preparator
            expected_ids = prep.item_id_map.external_ids.copy()
            prep.process_dataset_train(dataset)
            np.testing.assert_array_equal(prep.item_id_map.external_ids, expected_ids)
            return get_probs(module)
        with patch.object(LogQLightningModule, '_calc_sampling_probs', rebuild_probs):
            restored = cls.load_from_checkpoint(ckpt)
    else:
        restored = cls.load_from_checkpoint(ckpt)
    if alternate:
        assert restored.recommend_batch_size==128
        restored.recommend_batch_size=256
    hist=pd.read_csv(dest/'epochs.csv')
    monitor = meta.get('monitor','val_loss')
    idx = hist[monitor].idxmax() if monitor == 'recall@10' else hist[monitor].idxmin()
    best=int(hist.loc[idx,'epoch'])
    assert best==1+torch.load(ckpt,weights_only=False,map_location='cpu')['epoch']
    if meta['smoke']:
        users=train.user_id.unique()[:48]
    else:
        test=pd.read_csv(path/'holdout.csv')
        users=test.user_id.unique()
    rec=restored.recommend(users=users,dataset=dataset,k=10,filter_viewed=True,on_unsupported_targets='warn')
    assert not rec.duplicated(['user_id','item_id']).any()
    assert not len(rec.merge(train,on=['user_id','item_id']))
    expected = set(users) - set(rec.user_id)
    assert set(rec.user_id) <= set(users)
    assert len(rec)==10*(len(users)-len(expected)) and rec.groupby('user_id').size().eq(10).all()
    report=dict(run=run,ckpt_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),best_epoch=best,
                recommendations=len(rec),unique_items=int(rec.item_id.nunique()),seen_or_duplicates=0,users_without_recommendations=sorted(map(int,expected)))
    if (dest/'top10.csv').exists():
        old=pd.read_csv(dest/'top10.csv')
        keys=['user_id','rank','item_id']
        def canonical(df):
            return df[keys].sort_values(keys).reset_index(drop=True)
        report['same_ranked_list']=canonical(rec).equals(canonical(old))
        assert report['same_ranked_list']
    if not meta['smoke']:
        computed=calc_metrics(metrics={k:METRICS[k] for k in ('ndcg@10','coverage@10','recall@10','hit_rate@10','precision@10')},
                    reco=rec,interactions=test,prev_interactions=train,catalog=train.item_id.unique())
        ref=pd.read_csv(dest/'results.csv').iloc[0]
        report['max_metric_abs_error']=max(abs(ref[k]-v) for k,v in computed.items())
        assert report['max_metric_abs_error']<1e-12
    report['verified']=True
    report['inference_batch_size']=restored.recommend_batch_size
    print(report)
    (dest/('batch256.json' if alternate else 'reloaded.json')).write_text(json.dumps(report,indent=2),encoding='utf8')
    del restored
    torch.cuda.empty_cache()
