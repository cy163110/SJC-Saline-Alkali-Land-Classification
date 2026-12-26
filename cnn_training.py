"""Source-only CNN training excerpt from Phase8A_Adaptive_Selection.py.

Requires pre-aligned, validated feature arrays supplied by the caller.
The original file-loading, outer testing and export workflow is omitted.
"""
import gc
import random
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, balanced_accuracy_score, average_precision_score
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from sjc_selection import (
    SEASONS, SEED, TRAIN_PER_CLASS, INNER_VALID_N, BATCH, EVAL_BATCH,
    MAX_EPOCHS, PATIENCE, LR, WEIGHT_DECAY,
)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def seed_all(n):
    random.seed(n); np.random.seed(n); torch.manual_seed(n)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(n)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False


def training_indices(y,pos):
    rng=np.random.default_rng(SEED+100*pos)
    a=np.flatnonzero(y==0); b=np.flatnonzero(y==1)
    if min(len(a),len(b))<TRAIN_PER_CLASS: raise ValueError('Not enough positive/negative samples')
    idx=np.r_[rng.choice(a,TRAIN_PER_CLASS,False),rng.choice(b,TRAIN_PER_CLASS,False)]
    rng.shuffle(idx)
    return idx


def cols_for(names, season):
    ss=SEASONS[season]
    cols=[i for i,n in enumerate(names) if any(n.startswith(s+'_') for s in ss)]
    if len(cols)!=13*len(ss): raise ValueError(f'Feature names cannot identify {season}')
    return np.asarray(cols,dtype=int)


def grid_for(data,cols,scaler,patch):
    g=np.zeros((1001,1001,len(cols)),dtype=np.float32)
    for a in range(0,len(data['y']),40000):
        b=min(a+40000,len(data['y']))
        sub=data['X'][a:b][:,cols]
        g[data['r'][a:b],data['c'][a:b]]=scaler.transform(sub).astype('float32')
    r=patch//2
    return np.pad(g,((r,r),(r,r),(0,0)),mode='constant')


class PatchDataset(Dataset):
    def __init__(self,grid,data,idx,patch):
        self.grid=grid; self.r=data['r'][idx]; self.c=data['c'][idx]
        self.y=data['y'][idx]; self.patch=patch
    def __len__(self): return len(self.y)
    def __getitem__(self,i):
        r=int(self.r[i]);c=int(self.c[i]);k=self.patch
        x=np.ascontiguousarray(self.grid[r:r+k,c:c+k].transpose(2,0,1),dtype='float32')
        return torch.from_numpy(x),torch.tensor(float(self.y[i]),dtype=torch.float32)


class CNN(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.features=nn.Sequential(nn.Conv2d(channels,32,3,padding=1),nn.ReLU(),
                                    nn.Conv2d(32,64,3,padding=1),nn.ReLU(),
                                    nn.AdaptiveAvgPool2d((1,1)))
        self.classifier=nn.Sequential(nn.Flatten(),nn.Linear(64,32),nn.ReLU(),
                                      nn.Dropout(.2),nn.Linear(32,1))
    def forward(self,x): return self.classifier(self.features(x)).flatten()


def loader(sets,batch,shuffle=False):
    d=sets[0] if len(sets)==1 else ConcatDataset(sets)
    return DataLoader(d,batch_size=batch,shuffle=shuffle,num_workers=0,
                      pin_memory=(DEVICE=='cuda'))


def run_epoch(model,load,opt=None):
    train=opt is not None;model.train(train)
    total=0.; count=0; crit=nn.BCEWithLogitsLoss()
    with torch.set_grad_enabled(train):
        for x,y in load:
            x=x.to(DEVICE);y=y.to(DEVICE)
            if train: opt.zero_grad(set_to_none=True)
            loss=crit(model(x),y)
            if train: loss.backward();opt.step()
            total+=float(loss.item())*len(y);count+=len(y)
    return total/max(count,1)


def scores(model,load):
    model.eval();arr=[]
    with torch.no_grad():
        for x,_ in load: arr.append(torch.sigmoid(model(x.to(DEVICE))).cpu().numpy())
    return np.concatenate(arr)


def fit_and_evaluate(data,trainwins,valwin,season,patch,outerpos,final=False,epochs=None):
    """Train on trainwins; optionally validate on valwin. Final mode uses exact given epochs."""
    cols=cols_for(data[trainwins[0]]['names'],season)
    center=np.vstack([data[w]['X'][data[w]['train_idx']][:,cols] for w in trainwins])
    sc=StandardScaler().fit(center);del center
    grids={};trainsets=[]
    for w in trainwins:
        grids[w]=grid_for(data[w],cols,sc,patch)
        trainsets.append(PatchDataset(grids[w],data[w],data[w]['train_idx'],patch))
    trload=loader(trainsets,BATCH,True)
    validload=None;valididx=None
    if valwin is not None:
        d=data[valwin]
        # Natural-prevalence validation, disjoint from fitting windows.
        rng=np.random.default_rng(SEED+100000+outerpos)
        valididx=rng.choice(len(d['y']),size=min(INNER_VALID_N,len(d['y'])),replace=False)
        grids[valwin]=grid_for(d,cols,sc,patch)
        validload=loader([PatchDataset(grids[valwin],d,valididx,patch)],EVAL_BATCH)
    seed_all(SEED+outerpos+ (100 if final else 0))
    model=CNN(len(cols)).to(DEVICE)
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    bestloss=float('inf');bestep=1;bad=0;bestweights=None
    for ep in range(1,(epochs if final else MAX_EPOCHS)+1):
        trloss=run_epoch(model,trload,opt)
        if final:
            if ep==epochs: print(f'    final epoch {ep}/{epochs} loss={trloss:.4f}',flush=True)
            continue
        valloss=run_epoch(model,validload,None)
        if valloss < bestloss-1e-4:
            bestloss=valloss;bestep=ep;bad=0
            bestweights={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        else: bad+=1
        if bad>=PATIENCE: break
    if not final:
        model.load_state_dict(bestweights)
        p=scores(model,validload)
        y=data[valwin]['y'][valididx]
        res={'SelectionF1':float(f1_score(y,p>=.5,zero_division=0)),
             'SelectionBA':float(balanced_accuracy_score(y,p>=.5)),
             'SelectionAP':float(average_precision_score(y,p)),
             'BestEpoch':int(bestep)}
    else:
        res={'model':model,'scaler':sc,'cols':cols,'epochs':epochs}
    del trload,validload,trainsets,grids,opt
    gc.collect()
    if DEVICE=='cuda':torch.cuda.empty_cache()
    if not final: del model; return res
    return res



def select_and_fit(data, windows, target):
    """Select and refit SJC using only source-window arrays.

    Supply each source window's X, y, r, c, names; target data are not needed.
    The return value includes the trained model and cached validation scores.
    """
    from sjc_selection import choose_configuration, split_source_windows
    inner_train, inner_val, sources = split_source_windows(windows, target)
    targetpos = windows.index(target)
    data = {w: dict(data[w]) for w in sources}
    for w in sources:
        data[w]['train_idx'] = training_indices(data[w]['y'], windows.index(w))

    arms, tested = choose_configuration(
        lambda season, patch: fit_and_evaluate(
            data, inner_train, inner_val, season, patch, targetpos
        )
    )
    season, patch = arms['Sequential_Joint']
    epochs = tested[(season, patch)]['BestEpoch']
    model = fit_and_evaluate(
        data, sources, None, season, patch, targetpos, final=True, epochs=epochs
    )
    return (season, patch), model, tested
