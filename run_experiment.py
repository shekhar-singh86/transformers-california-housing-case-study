"""Original, compact FT-style regression benchmark; see README for protocol."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('MKL_NUM_THREADS', '2')
import argparse, copy, hashlib, json, platform, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import torch
from torch import nn

class Block(nn.Module):
    def __init__(self, first=False):
        super().__init__()
        self.norm1 = nn.Identity() if first else nn.LayerNorm(32)
        self.attn = nn.MultiheadAttention(32, 4, dropout=0.1, batch_first=True)
        self.norm2 = nn.LayerNorm(32)
        self.fc1, self.fc2 = nn.Linear(32, 128), nn.Linear(64, 32)
        self.drop = nn.Dropout(0.1)
    def forward(self, x):
        z = self.norm1(x)
        x = x + self.drop(self.attn(z,z,z,need_weights=False)[0])
        a,b = self.fc1(self.norm2(x)).chunk(2,dim=-1)
        return x + self.drop(self.fc2(self.drop(torch.relu(a)*b)))

class SmallFTTransformer(nn.Module):
    """Numerical tokens x_j*w_j+b_j, CLS, pre-norm attention, ReGLU."""
    def __init__(self, n_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_features,32))
        self.bias = nn.Parameter(torch.empty(n_features,32))
        self.cls = nn.Parameter(torch.empty(1,1,32))
        for v in [self.weight,self.bias,self.cls]: nn.init.uniform_(v,-32**-0.5,32**-0.5)
        self.blocks = nn.Sequential(Block(first=True),Block())
        self.head = nn.Sequential(nn.LayerNorm(32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x):
        tokens=x.unsqueeze(-1)*self.weight+self.bias
        tokens=torch.cat([self.cls.expand(x.shape[0],-1,-1),tokens],dim=1)
        return self.head(self.blocks(tokens)[:,0]).squeeze(-1)

def predict(model,x):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(a)).numpy() for a in np.array_split(x,max(1,(len(x)+511)//512))])

def fit_transformer(x,y,xv,yv,seed,epochs,patience,output):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model=SmallFTTransformer(x.shape[1])
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=0.00001)
    ym,ys=float(y.mean()),float(y.std())
    yt=torch.from_numpy(((y-ym)/ys).astype('float32'))
    xt=torch.from_numpy(x)
    generator=torch.Generator().manual_seed(seed)
    best,best_epoch,state=float('inf'),0,None
    history=[];start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(x),generator=generator).split(256):
            optimizer.zero_grad(set_to_none=True)
            loss=nn.functional.mse_loss(model(xt[ids]),yt[ids]);loss.backward()
            optimizer.step()
        val=float(mean_squared_error(yv,predict(model,xv)*ys+ym)**.5)
        history.append({'epoch':epoch,'validation_rmse':val})
        if val<best-1e-6:
            best,best_epoch,state=val,epoch,copy.deepcopy(model.state_dict())
        if epoch==1 or epoch%10==0:print(f'seed {seed} epoch {epoch}: validation RMSE {val:.4f}',flush=True)
        if epoch-best_epoch>=patience:break
    seconds=time.perf_counter()-start
    model.load_state_dict(state)
    pd.DataFrame(history).to_csv(output/f'learning_curve_seed_{seed}.csv',index=False)
    torch.save({'state_dict':state,'target_mean':ym,'target_std':ys,'n_features':x.shape[1]},output/f'transformer_seed_{seed}.pt')
    return model,ym,ys,seconds,best_epoch,len(history),sum(p.numel() for p in model.parameters())

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--trial',action='store_true',help='10 epochs, seed 42, validation only; never reports test results')
    parser.add_argument('--output',type=Path,default=Path('results'))
    parser.add_argument('--data-home',default=None)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    ds=fetch_california_housing(data_home=args.data_home)
    x,y=ds.data,ds.target
    digest=hashlib.sha256(np.ascontiguousarray(np.column_stack([x,y])).tobytes()).hexdigest()
    protocol={'mode':'trial' if args.trial else 'full','split_seeds':[42] if args.trial else [42,43,44],
      'split_proportions':[0.6,0.2,0.2],'dataset_shape':list(x.shape),'dataset_sha256':digest,
      'target_unit':'100,000 US dollars (1990 census block-group median house value)',
      'feature_names':list(ds.feature_names),'max_epochs':10 if args.trial else 150,'patience':20,
      'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
      'sklearn':sklearn.__version__,'torch':torch.__version__,'platform':platform.platform(),
      'torch_threads':2,'device':'cpu','transformer_parameters':sum(p.numel() for p in SmallFTTransformer(8).parameters()),
      'note':'Fixed configurations, no hyperparameter search. Split seeds also set initialization and minibatch randomness.'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    rows=[]
    for seed in protocol['split_seeds']:
        trainval,test=train_test_split(np.arange(len(y)),test_size=.2,random_state=seed)
        train,val=train_test_split(trainval,test_size=.25,random_state=seed)
        assert not(set(train)&set(val) or set(train)&set(test) or set(val)&set(test))
        assert len(train)+len(val)+len(test)==len(y)
        np.savez(out/f'splits_seed_{seed}.npz',train=train,validation=val,test=test)
        scale=StandardScaler().fit(x[train])
        scaled={name:scale.transform(x[ids]).astype('float32') for name,ids in [('train',train),('val',val),('test',test)]}
        np.savez(out/f'scaler_seed_{seed}.npz',mean=scale.mean_,scale=scale.scale_)
        evaluation=val if args.trial else test
        eval_name='val' if args.trial else 'test'
        for name,model in [('Mean predictor',DummyRegressor(strategy='mean')),('Ridge regression',Ridge(alpha=1.0)),('Gradient-boosted trees',HistGradientBoostingRegressor(learning_rate=.05,max_iter=300,max_leaf_nodes=31,l2_regularization=1.0,early_stopping=False,random_state=seed))]:
            start=time.perf_counter();model.fit(scaled['train'],y[train]);seconds=time.perf_counter()-start
            pred=model.predict(scaled[eval_name])
            row={'seed':seed,'model':name,'evaluation_set':eval_name,'rmse':float(mean_squared_error(y[evaluation],pred)**.5),'mae':float(mean_absolute_error(y[evaluation],pred)),'r2':float(r2_score(y[evaluation],pred)),'fit_seconds':seconds,'best_epoch':None,'epochs_run':None}
            rows.append(row);np.save(out/f'predictions_{name.replace(" ","_")}_{seed}.npy',pred)
            print(row,flush=True)
        model,ym,ys,seconds,best_epoch,ran,npar=fit_transformer(scaled['train'],y[train],scaled['val'],y[val],seed,protocol['max_epochs'],20,out)
        pred=predict(model,scaled[eval_name])*ys+ym
        row={'seed':seed,'model':'Small FT-Transformer','evaluation_set':eval_name,'rmse':float(mean_squared_error(y[evaluation],pred)**.5),'mae':float(mean_absolute_error(y[evaluation],pred)),'r2':float(r2_score(y[evaluation],pred)),'fit_seconds':seconds,'best_epoch':best_epoch,'epochs_run':ran}
        rows.append(row);np.save(out/f'predictions_transformer_{seed}.npy',pred)
        print(row,flush=True)
        pd.DataFrame(rows).to_csv(out/'per_run_results.csv',index=False)
    df=pd.DataFrame(rows)
    summary=df.groupby('model',sort=False).agg(runs=('seed','count'),rmse_mean=('rmse','mean'),rmse_sd=('rmse','std'),mae_mean=('mae','mean'),mae_sd=('mae','std'),r2_mean=('r2','mean'),fit_seconds_mean=('fit_seconds','mean'))
    summary.to_csv(out/'summary.csv');print(summary.to_string(),flush=True)
if __name__=='__main__':main()
