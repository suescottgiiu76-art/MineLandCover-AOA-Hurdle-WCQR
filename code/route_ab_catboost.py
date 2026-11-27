from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import route_ab_accelerated_compute as frozen
from route_ab_models import GAMMAS, REGIONS, gate
from run_route_ab import KINDS, VARIANTS, hash_file, quantile_correction, write_json, write_table

RESULT=None
BASE=None
REFERENCE=105
MIX=(0.,.25,.50,.75)
FULL_NAME="RouteA_CatBoost"
BASELINE_NAME="CatBoost_MAE_MatchedFeatures"


def init(root):
    global RESULT,BASE
    frozen.init(root,"A")
    root=Path(root)
    RESULT=root/"results_route_AB_final"
    BASE=root/"results_route_AB_accelerated"


def cat_fit(x, y, tr, te, h, seed, direct):
    from catboost import CatBoostRegressor
    cfg=dict(iterations=150,depth=5,learning_rate=.075,random_seed=seed,task_type="CPU",
             thread_count=4,allow_writing_files=False,verbose=False)
    v,w=x[tr],x[te]
    center=np.log1p(100*h)
    loss=np.log1p(100*y[tr])-center[tr]
    resid=CatBoostRegressor(**cfg,loss_function="MAE").fit(v,loss).predict(w)
    standalone=CatBoostRegressor(**cfg,loss_function="MAE").fit(v,y[tr]).predict(w)
    direct_mean=None
    if direct:
        direct_mean=CatBoostRegressor(**cfg,loss_function="RMSE").fit(v,y[tr]).predict(w)
    return np.expm1(np.maximum(center[te]+resid,0))/100,np.maximum(standalone,0),direct_mean


def mix_med(resid_center, hurdle_mid, weight):
    x=(1-weight)*np.log1p(100*resid_center)+weight*np.log1p(100*hurdle_mid)
    return np.expm1(x)/100


def key_for(*parts):
    return "__".join(map(str,parts))


def keys(data):
    return pd.MultiIndex.from_frame(data[["record_id","target_year"]])


def lock_case(cohort,region,feature,scope):
    from time import monotonic
    t=monotonic()
    case=key_for(cohort,region,feature)
    receipt=RESULT/"locked_cv"/f"{case}.json"
    output=receipt.with_suffix(".parquet")
    reference=BASE/"locked_cv"/"A"/f"{case}.parquet"
    old_receipt=reference.with_suffix(".json")
    old=json.loads(old_receipt.read_text(encoding="utf-8"))
    input_hash=hash_file(reference)
    assert old["reference_seed"]==REFERENCE and input_hash==old["oof_hash"]
    if receipt.is_file():
        row=json.loads(receipt.read_text(encoding="utf-8"))
        assert row["scope"]==scope and row["hash"]==hash_file(output) and row["input_oof_sha256"]==input_hash
        return row
    d=frozen.DATA[cohort][0]
    tr,_,_,_,_,_=frozen.split_data(cohort,region,feature,-1)
    y=d.y.to_numpy()
    h=d.h5.to_numpy()
    pred=np.full(len(d),np.nan)
    mae=np.full(len(d),np.nan)
    for fold in range(5):
        fit,val,x,_,_,_=frozen.split_data(cohort,region,feature,fold)
        pred[val],mae[val],_=cat_fit(x,y,fit,val,h,REFERENCE,False)
    ref=pd.read_parquet(reference).set_index(["record_id","target_year"])
    ordered=ref.reindex(keys(d.iloc[tr]))
    assert not ordered.isna().any(axis=None)
    assert np.allclose(ordered.y,y[tr],rtol=0,atol=1e-14)
    assert np.isfinite(pred[tr]).all() and np.isfinite(mae[tr]).all()
    assert np.array_equal(ordered["spatial_fold"],d.record_id.iloc[tr].map(frozen.FOLDS[region]))
    regions=d.region.to_numpy()[tr]
    def macro(point):
        return float(np.mean([np.abs(point[regions==rr]-y[tr][regions==rr]).mean()
                              for rr in REGIONS if rr!=region]))
    scores=[]
    for weight in MIX:
        v=mix_med(pred[tr],ordered.mid.to_numpy(float),weight)
        for gamma in GAMMAS:
            med=gate(v,h[tr],ordered.ratio.to_numpy(float),gamma,ordered.p.to_numpy(float)<=.5)
            scores.append(dict(hurdle_weight=weight,gamma=gamma,source_macro_MAE=macro(med)))
    winner=min(scores,key=lambda x:x["source_macro_MAE"])
    error=np.abs(y[tr]-mae[tr])
    q=float(quantile_correction(error,np.ones(len(tr)),np.ones(1))[0])
    audit=d.iloc[tr].reset_index(drop=True).assign(reference_seed=REFERENCE,
        fold=d.record_id.iloc[tr].map(frozen.FOLDS[region]).to_numpy(),cat_residual_center=pred[tr],
        catboost_mae=mae[tr],event_probability=ordered.p.to_numpy(),raw_hurdle_median=ordered.mid.to_numpy(),
        original_aoa_ratio=ordered.ratio.to_numpy())
    write_table(output,audit)
    row=dict(scope=scope,key=case,hash=hash_file(output),reference_seed=REFERENCE,inner_folds=5,
             winner=winner,candidates=scores,standalone_source_macro_MAE=macro(mae[tr]),
             standalone_global_oof_correction=q,input_oof_sha256=input_hash,seconds=monotonic()-t)
    write_json(receipt,row)
    return row


def fit_case(cohort,region,feature,seed,scope):
    from time import monotonic
    t=monotonic()
    split=key_for(cohort,region,feature)
    case=key_for(cohort,region,feature,seed)
    lock=RESULT/"locked_cv"/f"{split}.json"
    receipt=RESULT/"predictions"/f"{case}.json"
    output=receipt.with_suffix(".parquet")
    meta=json.loads(lock.read_text(encoding="utf-8"))
    assert meta["scope"]==scope and meta["reference_seed"]==REFERENCE
    old_path=BASE/"route_parts"/"A"/f"{case}.parquet"
    old_rec=old_path.with_suffix(".json")
    old=json.loads(old_rec.read_text(encoding="utf-8"))
    old_hash=hash_file(old_path)
    assert old_hash==old["hash"] and old["seed"]==seed
    if receipt.is_file():
        saved=json.loads(receipt.read_text(encoding="utf-8"))
        assert saved["scope"]==scope and saved["hash"]==hash_file(output)
        assert saved["source_lock_sha256"]==hash_file(lock) and saved["xgb_prediction_sha256"]==old_hash
        return saved
    d=frozen.DATA[cohort][0]
    tr,te,x,ratio,_,_=frozen.split_data(cohort,region,feature,-1)
    y=d.y.to_numpy()
    h=d.h5.to_numpy()
    center,standalone,direct_mean=cat_fit(x,y,tr,te,h,seed,True)
    part=pd.read_parquet(old_path)
    frame=d.iloc[te].reset_index(drop=True).assign(cohort=cohort,feature_group=feature,seed=seed)
    xgb={v:part[(part.model=="RouteA")&(part.variant==v)].set_index(["record_id","target_year"]).reindex(keys(frame))
         for v in VARIANTS}
    for a in xgb.values():
        assert np.allclose(a["y"],frame["y"],rtol=0,atol=1e-14)
        assert np.isfinite(a[["lower90","upper90","event_probability","y_pred"]]).all(axis=None)
    p=xgb["full"].event_probability.to_numpy()
    raw_hurdle=xgb["no_aoa"].y_pred.to_numpy()
    raw=mix_med(center,raw_hurdle,meta["winner"]["hurdle_weight"])
    gamma=meta["winner"]["gamma"]
    median=gate(raw,h[te],ratio,gamma,p<=.5)
    mean=gate(np.maximum(direct_mean,0),h[te],ratio,gamma,np.zeros(len(te),dtype=bool))
    rows=[]
    for v,a in xgb.items():
        prediction=np.where(p<=.5,0,raw) if v=="no_aoa" else mean if v=="no_hurdle_median" else median
        rows.append(frame.assign(model=FULL_NAME,variant=v,y_pred=prediction,lower90=a.lower90.to_numpy(),
                    upper90=a.upper90.to_numpy(),event_probability=p,pooled_fallback_n=a.pooled_fallback_n.to_numpy()))
    q=meta["standalone_global_oof_correction"]
    rows.append(frame.assign(model=BASELINE_NAME,variant="baseline",y_pred=standalone,
                             lower90=np.maximum(standalone-q,0),upper90=standalone+q,
                             event_probability=np.nan,pooled_fallback_n=0))
    result=pd.concat(rows,ignore_index=True)
    assert len(result)==len(te)*6
    assert np.isfinite(result[["y_pred","lower90","upper90"]]).all(axis=None)
    assert (result.lower90<=result.upper90).all()
    assert not result.duplicated(["record_id","target_year","model","variant"]).any()
    write_table(output,result)
    row=dict(scope=scope,key=case,seed=seed,reference_seed=REFERENCE,hash=hash_file(output),rows=len(result),
             source_lock_sha256=hash_file(lock),xgb_prediction_sha256=old_hash,inner_fit_count=0,
             seconds=monotonic()-t)
    write_json(receipt,row)
    return row
