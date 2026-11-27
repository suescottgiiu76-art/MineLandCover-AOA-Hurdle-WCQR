from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from route_ab_models import (
    GAMMAS, GRID_A, GRID_B, REGIONS, SEEDS, aoa_ratio, baselines, density_ratio,
    gate, load_cohorts, neural_predictions, np, pd, psutil, standardize,
    summarize_raw, threads_budget, torch, tree_predictions,
)

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger("route_ab")
KINDS = ("H5", "RF_M1norm_MSE", "CatBoost_M1norm_RMSE", "CatBoost_M1norm_MAE", "Traditional_Two_Part_Soft")
VARIANTS = ("full", "no_aoa", "no_hurdle_median", "no_probability_stratification", "no_density_ratio")
BINS = (.25, .5, .75)


def hash_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, record):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_table(path, data):
    tmp = path.with_suffix(path.suffix+".tmp")
    if path.suffix == ".parquet":
        data.to_parquet(tmp, compression="zstd", index=False)
    else:
        data.to_csv(tmp, encoding="utf-8-sig", index=False)
    tmp.replace(path)


def resources():
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(ROOT.anchor)
    ans = dict(cpu_percent=psutil.cpu_percent(), ram_used_GiB=memory.used/2**30, ram_percent=memory.percent,
               cpu_logical=psutil.cpu_count(), ram_total_GiB=memory.total/2**30,
               disk_used_TiB=disk.used/2**40, disk_total_TiB=disk.total/2**40, disk_percent=disk.percent,
               available_GiB=memory.available/2**30)
    cmd = ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,memory.free", "--format=csv,noheader,nounits"]
    try:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        sample = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True, creationflags=flags)
        util, used, total, free = map(int, sample.stdout.splitlines()[0].split(","))
        ans.update(gpu_utilization_percent=util, gpu_memory_MiB=used, gpu_total_MiB=total, gpu_free_MiB=free)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return ans


class Monitor:
    def __init__(self, run, scope, jobs):
        self.run = run
        self.scope = scope
        self.jobs = jobs
        self.start = time.time()
        self.done = 0
        self.message = ""
        self.active = {}
        self.events = []
        self.epoch_rows = []
        self.ack = None
        self.paused = False
        self.last_sample = 0
        self.health = {}
        self.history = []
        self.last_stage = None

    def update(self, stage, msg, **extra):
        now = time.time()
        if now-self.last_sample >= 2 or not self.health:
            self.health = resources()
            self.last_sample = now
            if not self.history or now-self.history[-1]["time"] >= 3:
                self.history.append(dict(time=now, **self.health))
                self.history = self.history[-120:]
        if stage != self.last_stage:
            self.events = (self.events+[{"time":now, "level":"INFO", "message":msg}])[-20:]
            self.last_stage = stage
        speed = (now-self.start)/self.done if self.done else None
        active_job = self.active.get("id", "")
        window = self.jobs[max(0,self.done-1):self.done+5]
        snapshot = {
            "project_name":"MineLandCover Route A/B",
            "pipeline":{"state":stage, "scope":self.scope, "current":active_job, "message":msg},
            "total_training":{"completed_runs":self.done, "total_runs":len(self.jobs),
                              "percent":round(100*self.done/len(self.jobs), 3)},
            "current":self.active,
            "timing":{"elapsed_seconds":now-self.start,
                      "remaining_seconds":speed*(len(self.jobs)-self.done) if speed else None,
                      "stopped":stage in ("failed","completed")},
            "control":{"state":"paused" if self.paused else "running", "ack_id":self.ack,
                       "message":"已保存最近一个完整任务的检查点" if self.paused else ""},
            "resources":self.health,
            "detail":{"hardware":self.health, "jobs":[dict(id=j, state="running" if j==active_job else "waiting")
                                                      for j in window], "events":self.events,
                      "epochs":self.epoch_rows[-40:], "history":self.history},
            **extra,
        }
        write_json(self.run/"state.json",snapshot)

    def boundary(self):
        while True:
            path = self.run/"control.json"
            if path.is_file():
                req = json.loads(path.read_text(encoding="utf-8"))
                if req.get("action") in ("pause", "resume") and req.get("id")!=self.ack:
                    self.ack = req["id"]
                    self.paused = req["action"]=="pause"
                    LOGGER.info("monitor control %s",req["action"])
            if not self.paused:
                return
            self.update("paused","当前任务已保存，等待开始")
            time.sleep(2)

    def wait_resources(self):
        while True:
            self.boundary()
            h = resources()
            reserve = max(4.*2**30, .15*psutil.virtual_memory().total)
            if (psutil.virtual_memory().available > reserve+2**30 and h.get("gpu_free_MiB", 0) >= 2600):
                return
            self.update("waiting_for_GPU_memory", "等待安全内存余量：可用显存至少 2.6 GB")
            time.sleep(5)

    def epoch(self, model, split, current, epochs, loss):
        assert np.isfinite(loss),f"non-finite neural loss in {split}"
        self.epoch_rows.append({"epoch": current, "source_loss":loss})
        self.active.update(method=model, epoch=current, epochs=epochs, train_loss=loss)
        self.update("running",f"{model} · {split} · 第 {current}/{epochs} 轮")


def quantile_correction(scores, weights, query_weight):
    order = np.argsort(scores, kind="stable")
    cum = np.cumsum(weights[order])
    cut = .9*(cum[-1] + query_weight)
    ix = np.searchsorted(cum,cut)
    if (ix == len(cum)).any():
        raise ValueError("CQR finite-sample bound is infinite for at least one query")
    return scores[order[ix]]


def calibrate(model, oof, raw, ycal, wcal, wtest, stratify, weighted):
    p0,p1=oof["p"],raw["p"]
    scores = np.maximum.reduce([oof["lo"]-ycal,ycal-oof["hi"],np.zeros(len(ycal))])
    if not weighted:
        wcal, wtest = np.ones_like(wcal),np.ones_like(wtest)
    edges = np.quantile(p0,BINS) if stratify else []
    bin0, bin1 = np.searchsorted(edges,p0,"right"), np.searchsorted(edges,p1,"right")
    q = np.empty(len(p1))
    fallback = 0
    for b in range(len(edges)+1):
        te = bin1==b
        if not te.any():
            continue
        ca = bin0==b
        local_eff = wcal[ca].sum()**2 / max(np.square(wcal[ca]).sum(),1.)
        if local_eff < 40 or .9*(wcal[ca].sum()+wtest[te].max()) > wcal[ca].sum():
            ca = np.ones(len(ycal),dtype=bool)
            fallback += int(te.sum())
        q[te] = quantile_correction(scores[ca],wcal[ca],wtest[te])
    return np.maximum(raw["lo"]-q,0), raw["hi"]+q, fallback


def train_job(cohort, cols, lags, x, xnorm, region, feature, seed, folds, monitor, smoke):
    y=cols.y.to_numpy()
    h5=cols.h5.to_numpy()
    years=cols.target_year.to_numpy(int)
    reg=cols.region.to_numpy()
    dev=(reg!=region)
    ext=(reg==region)
    if cohort=="panel":
        dev &= years<=2020
        ext &= years>=2021
    tr=np.flatnonzero(dev)
    te=np.flatnonzero(ext)
    assert not set(cols.iloc[tr].block100_id).intersection(cols.iloc[te].block100_id)
    assert (cohort!="panel" or years[tr].max()<years[te].min())
    threads=threads_budget()
    oof = {model:{k:np.full(len(cols),np.nan) for k in ("p","lo","hi","mid","ratio","direct")}
           for model in ("RouteA","RouteB")}
    base_oof = {model:np.full(len(cols),np.nan) for model in KINDS}
    membership=np.fromiter((folds[i] for i in cols.record_id),int,len(cols))
    final={}
    for fold in [0,1,2,3,4,-1]:
        if fold<0:
            a,b=tr,te
        else:
            a,b=tr[membership[tr]!=fold],tr[membership[tr]==fold]
            assert not set(cols.iloc[a].block100_id).intersection(cols.iloc[b].block100_id)
        label="来源空间折 "+str(fold+1) if fold>=0 else "完整来源训练"
        xx=standardize(x,a)
        ratio=aoa_ratio(xx[a],xx[b])
        monitor.active.update(method="Route A", batch=fold+1 if fold>=0 else 6, batches=6, epoch=None, epochs=None)
        monitor.update("running",f"Route A · {label}")
        pp,qq,mean=tree_predictions(xx[a],y[a],xx[b],seed,threads,smoke,means=fold<0)
        ra = summarize_raw(pp,qq,mean,GRID_A)
        monitor.epoch_rows=[]
        pp,qq,mean=neural_predictions(xx[a],lags[a],h5[a],y[a],xx[b],lags[b],h5[b],seed,
            lambda e,n,l: monitor.epoch("Route B",label,e,n,l),smoke)
        rb = summarize_raw(pp,qq,mean,GRID_B)
        raws={"RouteA":ra,"RouteB":rb}
        other={}
        if feature=="core":
            monitor.active.update(method="基线", epoch=None, epochs=None)
            monitor.update("running",f"基线 · {label}")
            other=baselines(xnorm,y,a,b,seed,threads,smoke)
            other["H5"]=h5[b]
        if fold==-1:
            final=raws
            break
        for model,r in raws.items():
            for k in ("p","lo","hi","mid"):
                oof[model][k][b]=r[k]
            oof[model]["ratio"][b]=ratio
        for model,v in other.items():
            base_oof[model][b]=v
    assert all(np.isfinite(d[k][tr]).all() for d in oof.values() for k in ("p","lo","hi","mid","ratio"))
    gammas={}
    tuning={}
    for model,od in oof.items():
        losses=[]
        for gamma in GAMMAS:
            pred=gate(od["mid"][tr],h5[tr],od["ratio"][tr],gamma,od["p"][tr]<=.5)
            loss=np.mean([np.abs(y[tr][reg[tr]==rr]-pred[reg[tr]==rr]).mean() for rr in REGIONS if rr!=region])
            losses.append(float(loss))
        gammas[model]=GAMMAS[int(np.argmin(losses))]
        tuning[model]={"gamma":gammas[model],"source_cv_macro_mae":dict(zip(map(str,GAMMAS),losses))}
    weights={}
    for year in np.unique(years[te]) if cohort=="panel" else (-1,):
        mask=years[te]==year if year>=0 else np.ones(len(te),dtype=bool)
        weights[year]=(mask,density_ratio(xx,tr,te[mask],np.r_[tr,te[mask]]))
    candidates=[]
    frame=cols.iloc[te].reset_index(drop=True).assign(cohort=cohort,feature_group=feature,seed=seed)
    def add(name,variant,point,lo,hi,p,falls=0):
        assert np.isfinite(np.column_stack([point,lo,hi])).all()
        assert (point>=0).all() and (lo>=0).all() and (hi>=lo).all()
        candidates.append(frame.assign(model=name,variant=variant,y_pred=point,lower90=lo,upper90=hi,
                                      event_probability=p,pooled_fallback_n=falls))
    for name,raw in final.items():
        d={k:v[tr] for k,v in oof[name].items()}
        full=gate(raw["mid"],h5[te],ratio,gammas[name],raw["p"]<=.5)
        direct=gate(raw["direct"],h5[te],ratio,gammas[name],np.zeros(len(te),dtype=bool))
        for variant in VARIANTS:
            lo,hi=np.zeros(len(te)),np.zeros(len(te))
            fallback=0
            for mask,w in weights.values():
                a,b,f=calibrate(name,d,{k:v[mask] for k,v in raw.items()},y[tr],w[:len(tr)],w[len(tr):],
                                variant!="no_probability_stratification",variant!="no_density_ratio")
                lo[mask],hi[mask]=a,b
                fallback+=f
            point=raw["mid"] if variant=="no_aoa" else direct if variant=="no_hurdle_median" else full
            add(name,variant,point,lo,hi,raw["p"],fallback)
    for name,p in other.items():
        errors=np.abs(base_oof[name][tr]-y[tr])
        assert np.isfinite(errors).all()
        q=quantile_correction(errors,np.ones(len(tr)),np.ones(1))[0]
        add(name,"baseline",p,np.maximum(p-q,0),p+q,np.nan)
    audit=cols.iloc[tr].reset_index(drop=True).assign(source_cv_fold=membership[tr])
    for name,od in oof.items():
        for k in ("p","lo","hi","mid","ratio"):
            audit[f"{name}_{k}"]=od[k][tr]
    for name,prediction in base_oof.items():
        if feature=="core":
            audit[f"{name}_point"]=prediction[tr]
    return pd.concat(candidates,ignore_index=True),audit,tuning


def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--smoke",action="store_true")
    arg.add_argument("--preflight",action="store_true")
    args=arg.parse_args()
    data=ROOT/"data"
    cohorts,folds,h5=load_cohorts(data)
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()==(12,0)
    if args.preflight:
        print(json.dumps({"h5_macro":sum(h5.values())/4,"h5_regional":h5,"snapshot":8885,"panel":44425},
                         ensure_ascii=False),flush=True)
        return
    run=ROOT/("smoke" if args.smoke else "results_route_AB")
    run.mkdir(exist_ok=True)
    for folder in ("checkpoints","source_oof","logs"):
        (run/folder).mkdir(exist_ok=True)
    logging.basicConfig(filename=run/"logs"/"training.log",encoding="utf-8",level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    combinations=[
        (c,r,f,s) for c,(_,_,features,_) in cohorts.items() for r in REGIONS
        for s in SEEDS for f in features
    ]
    # Interleave outer regions and seeds so early checkpoints span all regions.
    combinations.sort(key=lambda a:(SEEDS.index(a[3]), list(cohorts).index(a[0]), REGIONS.index(a[1]),a[2]))
    if args.smoke:
        combinations=[("snapshot","Africa","core",105)]
    files=[*data.glob("*"),ROOT/"route_ab_models.py",ROOT/"run_route_ab.py",ROOT/"route_ab_report.py",
           ROOT/"Frozen_Protocol.md"]
    hashes={str(f.relative_to(ROOT)):hash_file(f) for f in files if f.is_file()}
    scope=hashlib.sha256(json.dumps([hashes,combinations],sort_keys=True).encode()).hexdigest()
    jobs=["__".join(map(str,x)) for x in combinations]
    protocol={"signature":scope,"seeds":list(SEEDS) if not args.smoke else [105],"expected_jobs":jobs,
              "smoke":args.smoke,"sha256":hashes,"h5_macro":sum(h5.values())/4,"h5_regional":h5}
    spec=run/"frozen_run.json"
    if spec.exists():
        assert json.loads(spec.read_text(encoding="utf-8"))==protocol,"checkpoint protocol differs"
    else:
        write_json(spec,protocol)
    monitor=Monitor(run,scope,jobs)
    monitor.update("probing","冻结输入、LOCO 成员与空间折已通过")
    try:
        for (cohort,region,feature,seed),key in zip(combinations,jobs):
            dst=run/"checkpoints"/f"{key}.parquet"
            cv_dst=run/"source_oof"/f"{key}.parquet"
            receipt=run/"checkpoints"/f"{key}.json"
            if receipt.is_file():
                saved=json.loads(receipt.read_text(encoding="utf-8"))
                assert saved["signature"]==scope and saved["predictions_sha256"]==hash_file(dst)
                assert saved["oof_sha256"]==hash_file(cv_dst)
                monitor.done+=1
                continue
            monitor.active={"id":key,"source":"3 个源区域","target":region,"seed":seed,"state":"running"}
            monitor.boundary()
            monitor.wait_resources()
            t=time.perf_counter()
            cols,lags,x,norm=cohorts[cohort]
            pred,cv,tune=train_job(cohort,cols,lags,x[feature],norm,region,feature,seed,folds[region],
                                   monitor,args.smoke)
            write_table(dst,pred)
            write_table(cv_dst,cv)
            write_json(receipt,{"signature":scope,"id":key,"predictions_sha256":hash_file(dst),
                "oof_sha256":hash_file(cv_dst),"prediction_rows":len(pred),"oof_rows":len(cv),
                "seconds":time.perf_counter()-t,"gamma_selection":tune})
            monitor.done+=1
            LOGGER.info("COMMITTED %d/%d %s rows=%d",monitor.done,len(jobs),key,len(pred))
            monitor.update("running",f"已保存 {monitor.done}/{len(jobs)} 项")
        monitor.active={}
        monitor.boundary()
        from route_ab_report import finalize
        finalize(run,protocol,monitor,torch)
    except BaseException as err:
        LOGGER.exception("RouteAB failed")
        monitor.update("failed",str(err))
        raise


if __name__=="__main__":
    main()
