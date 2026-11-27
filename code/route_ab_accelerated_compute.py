from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from run_route_ab import KINDS, VARIANTS, write_json, write_table, hash_file, quantile_correction
from route_ab_models import (
    GAMMAS, GRID_B, REGIONS, HurdleNet, aoa_ratio, density_ratio, gate, load_cohorts,
    psutil, standardize, summarize_raw, torch,
)

GRID_A = np.array([.05, .20, .50, .80, .90, .95])
THREADS = 4
REFERENCE = 105
DATA = FOLDS = OUT = None
GPU = {}


def init(root, route):
    global DATA, FOLDS, OUT
    root = Path(root)
    DATA, FOLDS, _ = load_cohorts(root/"data")
    OUT = root/"results_route_AB_accelerated"
    if route == "B":
        assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        torch.set_num_threads(1)
        tensor = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device="cuda")
        for cohort, (d,lags,x,_) in DATA.items():
            GPU[cohort] = {
                "features":{name:tensor(v) for name,v in x.items()},
                "sequence":tensor(np.log1p(100*lags[:,::-1])[...,None]),
                "y":tensor(d.y.to_numpy()),"h":tensor(np.log1p(100*d.h5.to_numpy()))
            }


@lru_cache(maxsize=80)
def split_data(cohort, region, feature, fold):
    d, _, groups, norm = DATA[cohort]
    fit = d.region.ne(region)
    test = d.region.eq(region)
    if cohort=="panel":
        fit &= d.target_year.le(2020)
        test &= d.target_year.ge(2021)
    fold_id = d.record_id.map(FOLDS[region]).to_numpy()
    if fold >= 0:
        test = fit & (fold_id == fold)
        fit &= fold_id != fold
    tr,te = np.flatnonzero(fit),np.flatnonzero(test)
    assert len(tr) and len(te)
    assert not set(d.block100_id.iloc[tr]).intersection(d.block100_id.iloc[te])
    if fold<0 and cohort=="panel":
        assert d.target_year.iloc[tr].max() < d.target_year.iloc[te].min()
    x = groups[feature]
    base = standardize(norm,tr)
    xstd = standardize(x,tr)
    ratio = aoa_ratio(xstd[tr],xstd[te])
    median = np.nanmedian(x[tr],axis=0)
    x_clean = np.where(np.isfinite(x[tr]),x[tr],median)
    sd = x_clean.std(0)
    sd[sd<1e-8]=1
    return tr,te,xstd,ratio,base,(median,x_clean.mean(0),sd)


def xgb_params(seed, trees):
    return dict(n_estimators=trees,max_depth=4,learning_rate=.055,subsample=.86,
                colsample_bytree=.85,tree_method="hist",device="cpu",max_bin=96,
                random_state=seed,verbosity=0,n_jobs=THREADS)


def cpu_fit(x, xn, y, tr, te, seed, baseline, direct, quick):
    from catboost import CatBoostRegressor
    from sklearn.ensemble import RandomForestRegressor
    from xgboost import XGBClassifier, XGBRegressor

    cfg=xgb_params(seed,4 if quick else 100)
    train,eval_,truth=x[tr],x[te],y[tr]
    pos=truth>0
    p=XGBClassifier(**cfg).fit(train,pos).predict_proba(eval_)[:,1]
    q=XGBRegressor(**cfg,objective="reg:quantileerror",quantile_alpha=GRID_A).fit(
        train[pos],np.log1p(100*truth[pos])).predict(eval_)
    q=np.maximum.accumulate(np.maximum(q,0),axis=1)
    direct_p=np.maximum(XGBRegressor(**cfg,objective="reg:squarederror").fit(train,truth).predict(eval_),0) if direct else None
    out={}
    if baseline:
        n=4 if quick else 150
        rf=RandomForestRegressor(n_estimators=n,min_samples_leaf=5,max_features=.75,
                                 random_state=seed,n_jobs=THREADS)
        v,w=xn[tr],xn[te]
        out["RF_M1norm_MSE"]=np.maximum(rf.fit(v,truth).predict(w),0)
        for loss in ("RMSE","MAE"):
            cb=CatBoostRegressor(iterations=n,depth=5,learning_rate=.075,random_seed=seed,task_type="CPU",
                                 thread_count=THREADS,allow_writing_files=False,verbose=False,loss_function=loss)
            out["CatBoost_M1norm_"+loss]=np.maximum(cb.fit(v,truth).predict(w),0)
        bp=XGBClassifier(**xgb_params(seed,n)).fit(v,pos).predict_proba(w)[:,1]
        bq=XGBRegressor(**xgb_params(seed,n)).fit(v[pos],truth[pos]).predict(w)
        out["Traditional_Two_Part_Soft"]=bp*np.maximum(bq,0)
    return summarize_raw(p,q,direct_p,GRID_A),out


def gpu_fit(cohort,feature,tr,te,norm,seed,quick,label):
    from torch import nn
    torch.manual_seed(seed)
    batch_size=2048
    epochs=1 if quick else 24
    table=GPU[cohort]
    tensor=lambda v: torch.as_tensor(np.ascontiguousarray(v),device="cuda",dtype=torch.float32)
    med,mu,sd=map(tensor,norm)
    mat=table["features"][feature]
    x=(torch.where(torch.isfinite(mat),mat,med)-mu)/sd
    s,h,y=(table[key] for key in ("sequence","h","y"))
    trains=torch.as_tensor(tr,device="cuda")
    tests=torch.as_tensor(te,device="cuda")
    q_grid=tensor(GRID_B)[None,:]
    model=HurdleNet(x.shape[1]).to("cuda")
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.001)
    model.train()
    for epoch in range(epochs):
        shuffled=trains[torch.randperm(len(tr),device="cuda")]
        for batch in shuffled.split(batch_size):
            opt.zero_grad(set_to_none=True)
            target=y[batch]
            with torch.amp.autocast("cuda",dtype=torch.bfloat16):
                logits,qs,direct=model(x[batch],s[batch],h[batch])
                pos=(target>0).float()
                e=torch.log1p(100*target)[:,None]-qs.float()
                pin=torch.maximum(q_grid*e,(q_grid-1)*e)
                pinball=(pin*pos[:,None]).sum()/(5*pos.sum().clamp(min=1))
                mse=(100*(direct.float()-target)).square().mean()
                loss=pinball+.15*nn.functional.binary_cross_entropy_with_logits(logits.float(),pos)+.025*mse
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
        if (epoch+1)%4==0 or epoch+1==epochs:
            loss_value=float(loss.detach())
            assert np.isfinite(loss_value)
            write_json(OUT/"gpu_progress.json",{"id":label, "epochs":epochs, "epoch":epoch+1, "train_loss":loss_value})
    model.eval()
    with torch.no_grad(),torch.amp.autocast("cuda",dtype=torch.bfloat16):
        p,q,direct=model(x[tests],s[tests],h[tests])
    values=[a.float().cpu().numpy() for a in (torch.sigmoid(p.float()),q.clamp(min=0),direct)]
    return summarize_raw(*values,GRID_B),{}


def fit_fold(route,cohort,region,feature,seed,fold,quick):
    d,_,_,_=DATA[cohort]
    y=d.y.to_numpy()
    tr,te,x,ratio,base,scale=split_data(cohort,region,feature,fold)
    if route=="A":
        raw,others=cpu_fit(x,base,y,tr,te,seed,feature=="core",fold<0,quick)
        if feature=="core": others["H5"]=d.h5.to_numpy()[te]
    else:
        raw,others=gpu_fit(cohort,feature,tr,te,scale,seed,quick,f"{cohort}__{region}__{feature}__{seed} / 折 {fold+1}")
    return tr,te,x,ratio,raw,others


def calibration_arrays(raw, y, x, d, tr, te, cohort):
    # Lock query corrections using source OOF scores and unlabeled target features.
    score=np.maximum.reduce([raw["lo"]-y[tr],y[tr]-raw["hi"],np.zeros(len(tr))])
    edges=np.quantile(raw["p"],[.25,.5,.75])
    bin0=np.searchsorted(edges,raw["p"],side="right")
    correction=np.empty((3,len(te),4))
    fallback=np.zeros_like(correction,dtype=bool)
    year=d.target_year.to_numpy()
    years=np.unique(year[te]) if cohort=="panel" else [-1]
    for yr in years:
        mask=year[te]==yr if yr>=0 else np.ones(len(te),dtype=bool)
        w=density_ratio(x,tr,te[mask],np.r_[tr,te[mask]])
        for mode in range(3):
            wc,wt=(np.ones(len(tr)),np.ones(mask.sum())) if mode==2 else (w[:len(tr)],w[len(tr):])
            for b in range(4):
                ca=(bin0==b) if mode!=1 else np.ones(len(tr),dtype=bool)
                sw=wc[ca].sum()
                neff=sw*sw/max(np.square(wc[ca]).sum(),1.)
                if neff<40 or .9*(sw+wt.max())>sw:
                    fallback[mode,mask,b]=True
                    ca=np.ones(len(tr),dtype=bool)
                correction[mode,mask,b]=quantile_correction(score[ca],wc[ca],wt)
    assert np.isfinite(correction).all()
    return edges,correction,fallback


def paths(route, key, locked=False):
    prefix=OUT/("locked_cv" if locked else "route_parts")/route
    return prefix/(key+(".npz" if locked else ".parquet")),prefix/(key+".json")


def lock_cv(route,cohort,region,feature,scope,quick=False):
    import time
    t=time.monotonic()
    key="__".join([cohort,region,feature])
    path,receipt=paths(route,key,locked=True)
    oof_path=path.with_suffix(".parquet")
    if receipt.exists():
        metadata=__import__("json").loads(receipt.read_text(encoding="utf-8"))
        assert metadata["scope"]==scope and metadata["hash"]==hash_file(path) and metadata["oof_hash"]==hash_file(oof_path)
        return metadata
    d,_,_,_=DATA[cohort]
    cols=("p","mid","lo","hi","ratio")
    oof={name:np.full(len(d),np.nan) for name in cols}
    extras={name:np.full(len(d),np.nan) for name in KINDS} if route=="A" and feature=="core" else {}
    for fold in range(5):
        a,b,_,ratio,raw,other=fit_fold(route,cohort,region,feature,REFERENCE,fold,quick)
        for c in cols[:-1]: oof[c][b]=raw[c]
        oof["ratio"][b]=ratio
        for c,v in other.items():extras[c][b]=v
    tr,te,x,ratio,_,_=split_data(cohort,region,feature,-1)
    assert all(np.isfinite(v[tr]).all() for v in [*oof.values(),*extras.values()])
    y=d.y.to_numpy()
    h=d.h5.to_numpy()
    rr=d.region.to_numpy()[tr]
    raw={name:v[tr] for name,v in oof.items()}
    # Only source OOF observations participate in selection; archive all five candidate scores.
    losses=[]
    for g in GAMMAS:
        p=gate(raw["mid"],h[tr],raw["ratio"],g,raw["p"]<=.5)
        losses.append(float(np.mean([np.abs(p[rr==r]-y[tr][rr==r]).mean() for r in REGIONS if r!=region])))
    gamma=GAMMAS[int(np.argmin(losses))]
    edges,q,fallback=calibration_arrays(raw,y,x,d,tr,te,cohort)
    bases={n:float(quantile_correction(np.abs(v[tr]-y[tr]),np.ones(len(tr)),np.ones(1))[0]) for n,v in extras.items()}
    prediction_keys=(d.record_id.astype(str)+"|"+d.target_year.astype(str)).to_numpy(dtype=str)[te]
    tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f: np.savez_compressed(f, keys=prediction_keys, edges=edges,q=q,fallback=fallback)
    tmp.replace(path)
    write_table(oof_path,d.iloc[tr].reset_index(drop=True).assign(reference_seed=REFERENCE,
        spatial_fold=d.record_id.iloc[tr].map(FOLDS[region]).to_numpy(), **raw,
        **{name: v[tr] for name,v in extras.items()}))
    meta=dict(scope=scope,hash=hash_file(path),oof_hash=hash_file(oof_path),reference_seed=REFERENCE,
              route=route,key=key,gamma=gamma,cv_macro_mae=dict(zip(map(str,GAMMAS),losses)),
              baseline_corrections=bases,seconds=time.monotonic()-t,source_rows=len(tr))
    write_json(receipt,meta)
    return meta


def fit_external(route,cohort,region,feature,seed,scope,quick=False):
    import json,time
    t=time.monotonic()
    key="__".join([cohort,region,feature])
    locked,record=paths(route,key,locked=True)
    path,receipt=paths(route,key+"__"+str(seed))
    meta=json.loads(record.read_text(encoding="utf-8"))
    assert meta["scope"]==scope and meta["reference_seed"]==REFERENCE and hash_file(locked)==meta["hash"]
    if receipt.exists():
        completed=json.loads(receipt.read_text(encoding="utf-8"))
        assert completed["scope"]==scope and completed["lock_sha256"]==hash_file(record) and completed["hash"]==hash_file(path)
        return completed
    d,_,_,_=DATA[cohort]
    tr,te,_,ratio,raw,others=fit_fold(route,cohort,region,feature,seed,-1,quick)
    frame=d.iloc[te].reset_index(drop=True).assign(cohort=cohort,feature_group=feature,seed=seed)
    h=frame.h5.to_numpy()
    outputs=[]
    def save(model,variant,p,lo,hi,prob,falls):
        assert np.isfinite(np.column_stack([p,lo,hi])).all() and (lo>=0).all() and (hi>=lo).all() and (p>=0).all()
        outputs.append(frame.assign(model=model,variant=variant,y_pred=p,lower90=lo,upper90=hi,
                                    event_probability=prob,pooled_fallback_n=int(falls)))
    full=gate(raw["mid"],h,ratio,meta["gamma"],raw["p"]<=.5)
    alternative=gate(raw["direct"],h,ratio,meta["gamma"],np.zeros(len(te),dtype=bool))
    with np.load(locked,allow_pickle=False) as state:
        assert np.array_equal(state["keys"],(frame.record_id.astype(str)+"|"+frame.target_year.astype(str)).to_numpy(dtype=str))
        ids=np.searchsorted(state["edges"],raw["p"],side="right")
        q,fb=state["q"],state["fallback"]
        ix=np.arange(len(te))
        for var in VARIANTS:
            mode=1 if var=="no_probability_stratification" else 2 if var=="no_density_ratio" else 0
            k=q[mode,ix,ids]
            point=raw["mid"] if var=="no_aoa" else alternative if var=="no_hurdle_median" else full
            save("Route"+route,var,point,np.maximum(raw["lo"]-k,0),raw["hi"]+k,raw["p"],fb[mode,ix,ids].sum())
    for name,v in others.items():
        q=meta["baseline_corrections"][name]
        save(name,"baseline",v,np.maximum(v-q,0),v+q,np.nan,0)
    result=pd.concat(outputs,ignore_index=True)
    assert not result.duplicated(["record_id","target_year","model","variant"]).any()
    write_table(path,result)
    done=dict(scope=scope,hash=hash_file(path),lock_sha256=hash_file(record),rows=len(result),
              route=route,key=key,seed=seed,reference_seed=REFERENCE,inner_fit_count=0,
              seconds=time.monotonic()-t)
    write_json(receipt,done)
    return done
