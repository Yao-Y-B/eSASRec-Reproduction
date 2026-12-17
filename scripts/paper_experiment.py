"""Run one or more separate, seeded experiments via the paper's RecTools setup."""
import argparse, os, time, sys, json, csv, hashlib, subprocess, shutil, logging, traceback
from pathlib import Path
from datetime import datetime
from contextlib import redirect_stdout, redirect_stderr
ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT/'upstream')
sys.path.insert(0,str(ROOT/'upstream'))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch, yaml, numpy as np, pandas as pd
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
from src.models.transformers import trainer as tr
from src.evaluation import common as ev
from src.utils import setup_deterministic,get_current_commit
from rectools.dataset import Dataset
from rectools.models import model_from_params
from rectools.metrics import calc_metrics
from src.val_schemes.time_split import METRICS,K
from rectools import Columns
import sampled_dot

def dump(path, d):
    path.write_text(json.dumps(d,default=str,indent=2,ensure_ascii=False),encoding='utf8')

def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def mb():
    return round(torch.cuda.max_memory_allocated()/2**20,1)

class Progress(pl.Callback):
    def __init__(self,dest):
        self.dest=dest
        self.rows=[]
        self.budget_stop=False
        self.deadline=None
        guard=ROOT/'budget_end'
        if os.getenv('ESASREC_FIT_UNTIL'):
            self.deadline=int(os.environ['ESASREC_FIT_UNTIL'])
        elif guard.is_file():
            self.deadline=int(guard.read_text())-640
    def on_train_epoch_start(self,trainer,pl_module):
        torch.cuda.reset_peak_memory_stats()
        self.t=time.perf_counter()
        self.train_max=0
    def on_train_batch_end(self,trainer,pl_module,outputs,batch,batch_idx):
        if batch_idx in (0,20,80) or (batch_idx+1)%1000==0:
            print(stamp(),'epoch',trainer.current_epoch+1,'batch',batch_idx+1,'/',trainer.num_training_batches,'loss',float(outputs['loss']), 'peak_MiB',mb(),flush=True)
    def on_validation_start(self,trainer,pl_module):
        self.train_max=mb()
        torch.cuda.reset_peak_memory_stats()
    def on_train_epoch_end(self,trainer,pl_module):
        torch.cuda.synchronize()
        row={'epoch':trainer.current_epoch+1,'seconds':round(time.perf_counter()-self.t,3),
             'train_peak_MiB':self.train_max,'val_peak_MiB':mb(),
             **{k:float(v) for k,v in trainer.callback_metrics.items()}}
        assert np.isfinite(row['val_loss'])
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.dest/'epochs.csv',index=False)
        print(stamp(),row,flush=True)
        if self.deadline and not trainer.should_stop and len(self.rows)<trainer.max_epochs:
            remaining=self.deadline-time.time()
            if remaining<row['seconds']*1.1:
                self.budget_stop=True
                trainer.should_stop=True
                print('Time limit approaching, retaining best completed validation checkpoint',flush=True)

PAPER_MODELS = {
    'A': ('baselines', 1),
    'P': ('baselines', 0),
    'B': ('layer_and_losses', 0),
    'C': ('layer_and_losses', 1),
    'M': ('layer_and_losses', 1),
    'D': ('layer_and_losses', 2),
    'Mixed': ('negatives', 0),
    'LogQ': ('negatives', 0),
    'InBatch': ('negatives', 1),
    'DenseAA': ('training_obj', 0),
    'AllAction': ('training_obj', 1),
    'NextAction': ('training_obj', 2),
    'BERT4Rec': ('training_obj', 3),
    'DenseGBCE': ('mixing', 0),
}


def select_sampler(spec, key):
    for option in spec['search_parameters']:
        if option['name'] == 'negative_sampler_kwargs.ratio':
            selected = 0.6
        elif option['name'] == 'lightning_module_type':
            selected = ('src.models.transformers.negative_sampler.mixed.LogQLightningModule'
                        if key == 'LogQ' else 'rectools.models.nn.transformers.lightning.TransformerLightningModule')
        else:
            raise ValueError(option)
        assert selected in option['choices']
        spec['fixed_parameters'][option['name']] = selected
    spec['search_parameters'] = None
    spec['comment'] = {'Mixed': 'Mixed-0.6', 'LogQ': 'Mixed-0.6+LogQ', 'InBatch': 'InBatch'}[key]


SPLITS = {
    'BA': ('beeradvocate_r','time_split'),
    'Kion': ('kion_r','time_split'),
    'ML20': ('ml_20m','time_split'),
    'Beauty': ('s3_beauty','leave_one_out'),
    'Sports': ('s3_sports','leave_one_out'),
    'Toys': ('s3_toys','leave_one_out'),
    'ML1': ('ml_1m','leave_one_out'),
    'ML20LOO': ('ml_20m','leave_one_out'),
    'ML20Large': ('ml_20m','leave_one_out'),
}


def model_config(dataset, group, key, loo):
    if not loo:
        file, idx = PAPER_MODELS[key]
        folder = dataset
    elif key not in ('B','C'):
        raise ValueError('Leave-one-out uses SASRec+SS or eSASRec')
    else:
        folder = 'loo'
        if dataset.startswith('s3_'):
            file = 's3_vanilla' if key == 'B' else dataset + '_ligr'
            idx = 0
        elif dataset == 'ml_1m':
            file, idx = dataset, int(key == 'C')
        else:
            file = dataset
            idx = 2 * int(key == 'C') + int(group == 'ML20Large')
    path = Path('configs/paper') / folder / (file + '.yaml')
    cfg = yaml.safe_load(path.read_text(encoding='utf8'))
    assert dataset in cfg['datasets']
    cfg['datasets'] = [dataset]
    return cfg, file, idx


def run(key,args):
    smoke=args.smoke
    is_pop=key=='P'
    dataset, scheme = SPLITS[args.group]
    loo = scheme == 'leave_one_out'
    prefix = ('CHECK_' if smoke else '') + args.group
    name=f"{prefix}-{key}-{'NA' if is_pop else args.seed}-{args.attempt:02d}"
    dest=ROOT/'runs'/name
    dest.mkdir(exist_ok=False)
    audit_name = 'audit' if args.group == 'BA' else f'{dataset}_{scheme}'
    audit=json.loads((ROOT/'data_audit'/(audit_name+'.json')).read_text(encoding='utf8'))
    path=Path('data') / dataset / scheme
    for k in (['train'] if smoke else ['train','holdout']):
        with (path/(k+'.csv')).open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==audit[k]['sha256']
    cfg,cfgfile,idx=model_config(dataset,args.group,key,loo)
    assert cfg['val_schemes'] == [scheme]
    spec=cfg['models'][idx]
    if cfgfile == 'negatives':
        select_sampler(spec, key)
    cfg['models']=[spec]
    spec['report_file_name']=name
    if args.readme_dim:
        assert dataset.startswith('s3_') and args.attempt > 1
        dim, = [o for o in spec['search_parameters'] if o['name']=='n_factors']
        assert dim['choices'] == [256]
        dim['choices'] = [64]
        spec['comment'] += '_readme_64'
    if args.archived:
        assert args.group == 'BA' and key in ('NextAction','AllAction','BERT4Rec','D')
        assert args.attempt > 1
        if key == 'D':
            spec['fixed_parameters']['use_key_padding_mask'] = False
        else:
            spec['cls'] = 'BERT4RecModel'
            spec['fixed_parameters']['use_causal_attn'] = True
        spec['comment'] += '_archive_diagnostic'
    if key=='M':  # Diagnostic only: align LiGR with authors' archived paper.csv.
        assert spec['fixed_parameters']['use_key_padding_mask'] is True
        spec['fixed_parameters']['use_key_padding_mask']=False
        spec['comment']='LiGR_SS_no_padding_mask'
    if key=='B' and not loo: # RecTools 0.13.0 uses "SASRec" in this class name
        p=spec['fixed_parameters']
        p['transformer_layers_type']=p['transformer_layers_type'].replace('SasRecTransformerLayers','SASRecTransformerLayers')
    if not is_pop:
        spec['fixed_parameters'].update(batch_size=args.batch,lr=0.001,recommend_batch_size=128)
    if args.workers:
        assert not is_pop
        spec['fixed_parameters']['dataloader_num_workers']=args.workers
    (dest/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf8')
    monitor = 'recall@10' if loo else 'val_loss'
    epoch_limit = 200 if dataset.startswith('s3_') else args.epochs
    meta=dict(id=name,model=key,archived=args.archived,dataset=dataset,scheme=scheme,monitor=monitor,seed=args.seed,commit=get_current_commit(),started=stamp(),pid=os.getpid(),
              batch=args.batch,patience=args.patience,max_epochs=1 if smoke else epoch_limit,
              scoring='tiled_fp32' if key not in ('A','P') else 'original',smoke=smoke,torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),command=sys.argv)
    dump(dest/'status.json',meta)
    with (dest/'run.log').open('w',encoding='utf8',buffering=1) as log,redirect_stdout(log),redirect_stderr(log):
        try:
            print(meta,flush=True)
            setup_deterministic(args.seed)
            tr.MAX_EPOCHS=meta['max_epochs']
            tr.PATIENCE=args.patience
            tr.SHOW_PROGRESS=False
            tr.LOGGER=CSVLogger(str(dest),name='lightning',version=0)
            recorder=Progress(dest)
            def trainer(**kwargs):
                kwargs['max_epochs'] = meta['max_epochs']
                kwargs['callbacks'] = kwargs['callbacks'] + [recorder]
                return pl.Trainer(**kwargs)
            tr.Trainer = trainer
            (params, _), = list(ev.iterate_model_params(spec))
            model=model_from_params(params)
            train=pd.read_csv(path/'train.csv')
            data=Dataset.construct(train)
            start=time.perf_counter()
            model.fit(data)
            meta['fit_seconds']=time.perf_counter()-start
            tr.Trainer=pl.Trainer
            ckpt=tr.get_ckpt_path(model)
            if not is_pop:
                recorder=next(cb for cb in model.fit_trainer.callbacks if isinstance(cb,Progress))
            if not is_pop:
                assert ckpt and Path(ckpt).is_file()
                state=torch.load(ckpt,map_location='cpu',weights_only=False)
                meta.update(best_epoch=1+state['epoch'],best_val_loss=min(r['val_loss'] for r in recorder.rows),
                            stop_epoch=len(recorder.rows),checkpoint=str(Path(ckpt).relative_to(ROOT)))
                optimum = (max if loo else min)(r[monitor] for r in recorder.rows)
                meta['best_validation_score'] = optimum
                assert abs(recorder.rows[meta['best_epoch']-1][monitor]-optimum)<1e-6
                assert all(torch.equal(v.cpu(),state['state_dict'][k]) for k,v in model.lightning_model.state_dict().items())
                meta['checkpoint_verified']=True
                meta['budget_stop']=recorder.budget_stop
                del state
            print('Best checkpoint verified',meta,flush=True)
            if smoke:
                users=train.user_id.unique()[:48]
            else:
                ho=pd.read_csv(path/'holdout.csv')
                users=ho.user_id.unique()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            rec=model.recommend(users=users,dataset=data,k=K,filter_viewed=True,on_unsupported_targets='warn')
            meta.update(recommend_seconds=time.perf_counter()-start,recommend_peak_MiB=mb())
            assert not rec.duplicated(['user_id','item_id']).any()
            assert rec.groupby('user_id').size().max()<=10
            assert rec.item_id.isin(train.item_id).all()
            assert not len(rec.merge(train,on=['user_id','item_id']))
            rec.to_csv(dest/'top10.csv',index=False)
            if not smoke:
                if loo:
                    from src.val_schemes.leave_one_out import METRICS as loo_metrics
                    metrics = dict(loo_metrics)
                    for extra in ('hit_rate@10','precision@10'):
                        metrics[extra] = METRICS[extra]
                elif args.group == 'BA':
                    metrics = METRICS
                else:
                    metrics = {k: METRICS[k] for k in ('recall@10','ndcg@10','precision@10','hit_rate@10','coverage@10')}
                scores=calc_metrics(metrics=metrics,reco=rec,interactions=ho,prev_interactions=train,catalog=train.item_id.unique())
                assert abs(scores['coverage@10']-rec.item_id.nunique()/train.item_id.nunique())<1e-10
                if loo:
                    for metric in ('recall@10','ndcg@10'):
                        scores[metric+'_all_users'] = scores[metric] * audit['correction']
                meta.update(recommended_users=rec.user_id.nunique(),distinct_items=rec.item_id.nunique())
                out=dict(comment=spec['comment'],cls=spec['cls'],dataset_name=cfg['datasets'][0],val_scheme=cfg['val_schemes'][0],
                         fit_time=meta['fit_seconds'],**scores,model_params=json.dumps(model.get_params(simple_types=True),default=str),
                         commit=meta['commit'],test_interactions=len(ho),train_interactions=len(train),ckpt=ckpt)
                pd.DataFrame([out]).to_csv(dest/'results.csv',index=False)
                print('SCORES',scores,flush=True)
            meta.update(finished=stamp(),status='complete')
        except BaseException as exc:
            meta.update(finished=stamp(),status='error',error=repr(exc))
            traceback.print_exc()
            raise
        finally:
            dump(dest/'status.json',meta)
    print(name,meta['status'],stamp(),flush=True)
    tr.Trainer=pl.Trainer

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('models',nargs='+',choices=list(PAPER_MODELS))
    ap.add_argument('--group',choices=list(SPLITS),default='BA')
    ap.add_argument('--readme-dim', action='store_true', help='S3 sensitivity check with README embedding size')
    ap.add_argument('--archived', action='store_true', help='BeerAdvocate historical class/attention diagnostic')
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--attempt',type=int,default=1)
    ap.add_argument('--seed',type=int,default=32)
    ap.add_argument('--patience',type=int)
    ap.add_argument('--epochs',type=int,default=100)
    ap.add_argument('--workers',type=int,default=0)
    ap.add_argument('--batch',type=int,default=128)
    args=ap.parse_args()
    if args.patience is None:
        args.patience = 10 if args.group == 'BA' else 50
    if not __debug__: raise RuntimeError('Do not disable assertions')
    for item in ('runs','env'):
        (ROOT/item).mkdir(exist_ok=True)
    assert torch.cuda.is_available()
    setup_deterministic(args.seed)
    errs=sampled_dot.check()
    print('GPU matched RecTools, maximum absolute discrepancies',errs,flush=True)
    dump(ROOT/'env'/('dot_' + args.group + '_' + '_'.join(args.models) + '.json'),errs)
    sampled_dot.install()
    for model_key in args.models:
        run(model_key,args)
        import gc
        gc.collect()
        torch.cuda.empty_cache()
