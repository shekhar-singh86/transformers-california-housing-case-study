"""Independently verify saved splits, preprocessing, predictions and summaries."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from run_experiment import SmallFTTransformer, predict

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path('results'))
    parser.add_argument('--data-home',default=None)
    args=parser.parse_args();out=args.results
    torch.set_num_threads(2)
    ds=fetch_california_housing(data_home=args.data_home);x,y=ds.data,ds.target
    protocol=json.loads((out/'protocol.json').read_text())
    checksum=hashlib.sha256(np.ascontiguousarray(np.column_stack([x,y])).tobytes()).hexdigest()
    assert checksum==protocol['dataset_sha256']
    runs=pd.read_csv(out/'per_run_results.csv')
    assert len(runs)==12 and set(runs.evaluation_set)=={'test'}
    for seed in [42,43,44]:
        split=np.load(out/f'splits_seed_{seed}.npz')
        tr,va,te=(split[k] for k in ['train','validation','test'])
        assert [len(tr),len(va),len(te)]==[12384,4128,4128]
        assert len(set(tr)|set(va)|set(te))==len(y)
        assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
        saved=np.load(out/f'scaler_seed_{seed}.npz');scaler=StandardScaler().fit(x[tr])
        np.testing.assert_array_equal(saved['mean'],scaler.mean_)
        np.testing.assert_array_equal(saved['scale'],scaler.scale_)
        xt=scaler.transform(x[te]).astype('float32')
        checkpoint=torch.load(out/f'transformer_seed_{seed}.pt',map_location='cpu',weights_only=True)
        model=SmallFTTransformer(8);model.load_state_dict(checkpoint['state_dict'])
        restored=predict(model,xt)*checkpoint['target_std']+checkpoint['target_mean']
        stored=np.load(out/f'predictions_transformer_{seed}.npy')
        np.testing.assert_allclose(restored,stored,rtol=1e-6,atol=1e-6)
        for _,row in runs[runs.seed==seed].iterrows():
            name='transformer' if row.model=='Small FT-Transformer' else row.model.replace(' ','_')
            pred=np.load(out/f'predictions_{name}_{seed}.npy')
            assert pred.shape==y[te].shape and np.isfinite(pred).all()
            metrics=[mean_squared_error(y[te],pred)**.5,mean_absolute_error(y[te],pred),r2_score(y[te],pred)]
            np.testing.assert_allclose(metrics,[row.rmse,row.mae,row.r2],atol=1e-12)
            if row.model=='Mean predictor':np.testing.assert_allclose(pred,y[tr].mean())
    summary=pd.read_csv(out/'summary.csv').set_index('model')
    for model,group in runs.groupby('model'):
        np.testing.assert_allclose(summary.loc[model,['rmse_mean','rmse_sd','mae_mean','mae_sd','fit_seconds_mean']].to_numpy(dtype=float),[group.rmse.mean(),group.rmse.std(ddof=1),group.mae.mean(),group.mae.std(ddof=1),group.fit_seconds.mean()],atol=1e-12)
    result={'status':'passed','checks':['Dataset checksum','Three disjoint 60/20/20 partitions','Training-only scaler parameters','All 12 saved prediction metrics','Three restored transformer checkpoints','Mean-predictor definition','Summary means and sample standard deviations'],'source_sha256':hashlib.sha256(Path('run_experiment.py').read_bytes()).hexdigest()}
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
