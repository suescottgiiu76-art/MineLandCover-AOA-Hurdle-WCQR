from __future__ import annotations

import importlib.metadata
import json
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_route_ab import KINDS, REGIONS, VARIANTS, hash_file, write_json, write_table

ALPHA=.1
GROUPS=["cohort","feature_group","model","variant"]
POINT=["MAE","RMSE","P90","P95","Top10_MAE"]
INTERVAL=["coverage","coverage_zero","coverage_positive","mean_width","IS90"]


def error_components(d):
    y=d.y.to_numpy()
    pred=d.y_pred.to_numpy()
    l,u=d.lower90.to_numpy(),d.upper90.to_numpy()
    return np.abs(y-pred), (l<=y)&(y<=u), u-l, (u-l)+2/ALPHA*(np.maximum(l-y,0)+np.maximum(y-u,0))


def statistics(d):
    err, cover, width, score=error_components(d)
    pos=d.y.to_numpy()>0
    top=max(1,int(np.ceil(.1*len(err))))
    return dict(MAE=err.mean(), RMSE=np.sqrt(np.square(err).mean()), P90=np.quantile(err,.9),
                P95=np.quantile(err,.95), Top10_MAE=np.partition(err,len(err)-top)[-top:].mean(),
                coverage=cover.mean(), coverage_zero=cover[~pos].mean() if (~pos).any() else np.nan,
                coverage_positive=cover[pos].mean() if pos.any() else np.nan, mean_width=width.mean(), IS90=score.mean(),
                rows=len(err), n_positive=int(pos.sum()), n_zero=int((~pos).sum()))


def per_seed(data):
    cols=GROUPS+["target_year","seed"]
    out=[]
    for name, frame in data.groupby(cols,sort=False):
        key=dict(zip(cols,name))
        rows=[]
        for region,d in frame.groupby("region",sort=False):
            rows.append(dict(region=region,estimand="regional",**statistics(d)))
        out.extend({**key,**row} for row in rows)
        out.append({**key,"region":"POOLED","estimand":"record_weighted",**statistics(frame)})
        if len(rows)==len(REGIONS):
            scores=pd.DataFrame(rows)
            out.append({**key,"region":"MACRO","estimand":"region_equal",
                **scores[POINT+INTERVAL].mean().to_dict(),
                **scores[["rows","n_positive","n_zero"]].sum().to_dict()})
    return pd.DataFrame(out)


def summarize(data):
    comps=per_seed(data)
    metrics=POINT+INTERVAL
    where=GROUPS+["target_year","region","estimand"]
    agg=comps.groupby(where,sort=True)[metrics].agg(["mean","std"])
    agg.columns=["_".join(col) for col in agg.columns]
    agg=agg.reset_index()
    counts=comps.groupby(where,sort=True).agg(seed_count=("seed","nunique"),rows_per_seed=("rows","min"),
                                              n_positive=("n_positive","min"),n_zero=("n_zero","min")).reset_index()
    agg=agg.merge(counts,on=where,validate="one_to_one")
    base=agg[agg.model.eq("H5")][["cohort","target_year","region","estimand","MAE_mean"]].rename(columns={"MAE_mean":"h5_mae"})
    result=agg.merge(base,on=["cohort","target_year","region","estimand"],how="left",validate="many_to_one")
    result["vs_H5_MAE_improvement_pct"]=100*(result.h5_mae-result.MAE_mean)/result.h5_mae
    return result,comps


def transfer_errors(d):
    e,cover,_,score=error_components(d)
    t=d[["record_id","target_year","region","block100_id","model","variant","feature_group"]].copy()
    t["MAE"]=e
    t["coverage"]=cover
    t["IS90"]=score
    keys=["record_id","target_year","region","block100_id","model","variant","feature_group"]
    return t.groupby(keys,sort=False,observed=True)[["MAE","coverage","IS90"]].mean().reset_index()


def all_contrasts(types):
    contrasts=[]
    full=[s for s in types if s[0] in ("RouteA","RouteB") and s[1]=="full"]
    for a in full:
        for b in sorted(types):
            by_variant=b[0]==a[0] and b[2]==a[2] and b[1]!="full"
            baseline=b[0] in KINDS
            across_routes=(a[0]=="RouteB" and b[0]=="RouteA" and b[1]=="full" and a[2]==b[2])
            across_features=(a[2]=="extended" and b[2]=="core" and a[:2]==b[:2])
            if by_variant or baseline or across_routes or across_features:
                contrasts.append((a,b))
    return contrasts


def paired_bootstrap(data):
    rows=[]
    for cohort,group in data.groupby("cohort"):
        e=transfer_errors(group)
        keys=["record_id","target_year","block100_id"]
        reps={}
        for ix,region in enumerate(REGIONS):
            region_rows=e[e.region.eq(region)]
            if region_rows.empty:
                continue
            exploded={tuple(key):x.set_index(keys)[["MAE","coverage","IS90"]].sort_index()
                      for key,x in region_rows.groupby(["model","variant","feature_group"],sort=True)}
            types=set(exploded)
            sample=next(iter(exploded.values()))
            blocks=sample.index.get_level_values("block100_id")
            _,inv=np.unique(blocks,return_inverse=True)
            n=int(inv.max())+1
            cnt=np.bincount(inv)
            rng=np.random.default_rng(np.random.SeedSequence([105,ix]))
            draw=rng.integers(0,n,size=(2000,n))
            weights=np.bincount((draw+np.arange(2000)[:,None]*n).ravel(),minlength=2000*n).reshape(2000,n)
            den=weights@cnt
            for a,b in all_contrasts(types):
                aa=exploded[a]
                bb=exploded[b]
                assert sample.index.equals(aa.index) and aa.index.equals(bb.index)
                delta=aa.to_numpy()-bb.to_numpy()
                blk=np.column_stack([np.bincount(inv,weights=delta[:,i]) for i in range(delta.shape[1])])
                boot=(weights@blk)/den[:,None]
                est=delta.mean(axis=0)
                item=reps.setdefault((a,b),[])
                item.append((boot,est))
                for i,metric in enumerate(aa.columns):
                    ci=np.quantile(boot[:,i],[.025,.975])
                    rows.append(dict(cohort=cohort,region=region,comparison=" / ".join(a)+" − "+" / ".join(b),
                                     metric=metric,delta=est[i],lower95=ci[0],upper95=ci[1],reps=2000,seed=105))
        for (a,b),items in reps.items():
            if len(items)!=len(REGIONS):
                continue
            boot=np.mean([x for x,_ in items],axis=0)
            est=np.mean([x for _,x in items],axis=0)
            for i,metric in enumerate(("MAE","coverage","IS90")):
                ci=np.quantile(boot[:,i],[.025,.975])
                rows.append(dict(cohort=cohort,region="MACRO",comparison=" / ".join(a)+" − "+" / ".join(b),
                                 metric=metric,delta=est[i],lower95=ci[0],upper95=ci[1],reps=2000,seed=105))
    return pd.DataFrame(rows)


def draw_figures(run, table):
    plot=table[(table.cohort=="snapshot") & (table.target_year==0) & (table.feature_group=="core") &
               (table.variant.isin(["full","baseline"]))]
    if plot.empty:
        return
    style=["Times New Roman","SimSun","DejaVu Serif"]
    plt.rcParams.update({"font.family":style,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.18,"axes.axisbelow":True})
    colors={"H5":"#8193A7","RouteA":"#0072B2","RouteB":"#CC511D"}
    output=run/"figures"
    output.mkdir(exist_ok=True)
    use=["H5","RouteA","RouteB"]
    pivot=plot[plot.region.isin(REGIONS)&plot.model.isin(use)].sort_values(["region","model"])
    write_table(output/"Figure_01_plot_data.csv",pivot)
    fig,axes=plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
    for j,model in enumerate(use):
        d=pivot[pivot.model.eq(model)].set_index("region").reindex(REGIONS)
        x=np.arange(len(REGIONS))+(.24*(j-1))
        axes[0].bar(x,d.MAE_mean,.22,label=model,color=colors[model])
        axes[1].scatter(x,d.coverage_positive_mean*100,label=model,color=colors[model],s=32)
    for ax in axes:
        ax.set_xticks(range(4),["非洲","拉美及加勒比","大洋洲","东南亚"],fontsize=8)
    axes[0].set_ylabel("平均绝对误差")
    axes[1].axhline(90,color="0.5",lw=1,ls="--")
    axes[1].set_ylabel("正转换记录覆盖率（%）")
    axes[0].legend(frameon=False)
    fig.savefig(output/"Figure_01_RouteAB.png",dpi=300)
    fig.savefig(output/"Figure_01_RouteAB.svg")
    plt.close(fig)


def validate_predictions(run, proto):
    parts=[]
    total=0
    observed=[]
    for key in proto["expected_jobs"]:
        receipt=json.loads((run/"checkpoints"/f"{key}.json").read_text(encoding="utf-8"))
        p=run/"checkpoints"/f"{key}.parquet"
        assert receipt["predictions_sha256"]==hash_file(p)
        d=pd.read_parquet(p)
        cohort,region,feature,seed=key.split("__")
        assert len(d)==receipt["prediction_rows"] and set(d.cohort)=={cohort} and set(d.region)=={region}
        assert set(d.seed)=={int(seed)} and set(d.feature_group)=={feature}
        assert np.isfinite(d[["y","y_pred","lower90","upper90"]]).all(axis=None)
        assert not d.duplicated(["model","variant","record_id","target_year"]).any()
        assert set(d[d.model.eq("RouteA")].variant)==set(VARIANTS)
        assert set(d[d.model.eq("RouteB")].variant)==set(VARIANTS)
        assert d.groupby(["model","variant"]).size().nunique()==1
        if cohort=="panel":
            assert sorted(d.target_year.unique())==[2021,2022]
        base=d.groupby(["record_id","target_year"])["y"].nunique()
        assert base.max()==1
        observed.append(len(base))
        total+=len(d)
        parts.append(d)
    if not proto["smoke"]:
        assert len(parts)==240
        d=pd.concat(parts,ignore_index=True)
        assert len(d[d.cohort.eq("snapshot")&d.feature_group.eq("core")&d.model.eq("H5")])==8885*20
        assert len(d[d.cohort.eq("panel")&d.model.eq("H5")])==8885*2*20
    else:
        d=pd.concat(parts,ignore_index=True)
    return d,total


def make_archive(run, protocol, monitor, outputs):
    p=run/"MineLandCover_RouteAB_Results.zip"
    tmp=p.with_suffix(".zip.tmp")
    entries=[*outputs,run/"frozen_run.json",run/"logs"/"training.log",*run.glob("checkpoints/*.json"),
        run/"06_runtime_and_hardware_log.json",run/"Frozen_Protocol.md",
        run/"run_route_ab.py",run/"route_ab_models.py",run/"route_ab_report.py"]
    entries+=list((run/"figures").glob("*"))
    unique=dict.fromkeys(entries)
    hashes={str(f.relative_to(run)).replace("\\","/"):hash_file(f) for f in unique}
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in unique:
            z.write(f,f.relative_to(run).as_posix())
        z.writestr("MANIFEST_SHA256.json",json.dumps(hashes,ensure_ascii=False,indent=2))
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        import hashlib
        for path,expected in hashes.items():
            with z.open(path) as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==expected
    tmp.replace(p)
    write_json(run/"archive_receipt.json",{"scope":protocol["signature"],"all_members_sha256_verified":True,
        "selected":[{"path":p.name,"bytes":p.stat().st_size,"sha256":hash_file(p)}]})


def finalize(run, protocol, monitor, torch):
    monitor.update("frozen_evaluation","校验各任务预测与冻结身份",
                   workflow={"label":"冻结进度","status":"核验中","percent":0,"detail":"逐批检查哈希及预测身份"})
    d,total=validate_predictions(run,protocol)
    write_table(run/"predictions_all.parquet",d)
    monitor.update("reporting","正在独立汇总点预测、区间和配对区块差异")
    annual=d[d.cohort.eq("panel")]
    table, details=summarize(d.assign(target_year=0))
    if not annual.empty:
        by_year, seeds_year=summarize(annual)
        table=pd.concat([table,by_year],ignore_index=True)
        details=pd.concat([details,seeds_year],ignore_index=True)
    pointcols=[c for c in table.columns if not any(c.startswith(k+"_") for k in INTERVAL)]
    intervalcols=[c for c in table.columns if not any(c.startswith(k+"_") for k in POINT)]
    boot=paired_bootstrap(d)
    variants=table[table.model.isin(["RouteA","RouteB"])].copy()
    full=variants[variants.variant.eq("full")]
    k=GROUPS[:3]+["target_year","region","estimand"]
    variants=variants.merge(full[k+["MAE_mean","coverage_mean","IS90_mean"]],on=k,suffixes=("_variant","_full"),validate="many_to_one")
    for c in ("MAE_mean","coverage_mean","IS90_mean"):
        variants["delta_"+c]=variants[c+"_variant"]-variants[c+"_full"]
    files={
        "01_point_prediction_summary.csv":table[table.cohort.eq("snapshot")][pointcols],
        "02_interval_calibration_summary.csv":table[intervalcols],
        "03_paired_block_bootstrap_95ci.csv":boot,
        "04_panel_44425_spacetime_summary.csv":table[table.cohort.eq("panel")],
        "05_ablation_study.csv":variants,
        "All_Seed_Regional_Metrics.csv":details,
    }
    for name,value in files.items():
        write_table(run/name,value)
    runtime={"seconds_this_invocation":time.time()-monitor.start,"gpu":torch.cuda.get_device_name(),
             "torch":torch.__version__,"cuda":torch.version.cuda,
             "python_dependencies":{name:importlib.metadata.version(name) for name in
                ("numpy","pandas","pyarrow","xgboost","catboost","scipy","scikit-learn","psutil","matplotlib")},
             "seeds":protocol["seeds"],"tasks":len(protocol["expected_jobs"]),"prediction_rows":total,
             "smoke_only":protocol["smoke"]}
    write_json(run/"06_runtime_and_hardware_log.json",runtime)
    heading="# Route A/B 最小测试" if protocol["smoke"] else "# Route A/B 冻结实验结果"
    anchor=table[(table.target_year==0)&(table.feature_group=="core")&
                 (table.region.eq("Africa" if protocol["smoke"] else "MACRO"))&
                 (table.variant.isin(["full","baseline"]))]
    lines=[heading,"",f"本次核验 {runtime['tasks']} 项任务、{total:,} 行外测预测。","",
           "| 队列 | 模型 | MAE | RMSE | 正转换覆盖率 | IS90 |","|---|---|---:|---:|---:|---:|"]
    for r in anchor.itertuples():
        lines.append(f"| {r.cohort} | {r.model} | {r.MAE_mean:.6f} | {r.RMSE_mean:.6f} | {r.coverage_positive_mean:.2%} | {r.IS90_mean:.6f} |")
    lines+=["","完整区域、年份和种子指标见 CSV。配对区间使用共享 100 km 空间块重采样。源区交叉拟合和密度比截断的区间按经验覆盖评价。",
            "多年面板使用 2018–2020 年源区拟合，2021–2022 年留区滚动一步。回顾性固定矿区面积参与归一化。",
            "事件是源产品转换代理，模型性能不提供生态修复真实性证据。"]
    (run/"07_executive_findings_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if protocol["smoke"]:
        monitor.update("completed","最小测试完成",workflow={"label":"冻结进度","status":"测试通过","percent":100})
        return
    draw_figures(run,table)
    for f in ("Frozen_Protocol.md","run_route_ab.py","route_ab_models.py","route_ab_report.py"):
        (run/f).write_bytes((run.parent/f).read_bytes())
    monitor.update("packaging","正在生成结果 ZIP 并校验成员",
                   packaging={"status":"核验中","detail":"逐成员 SHA-256","percent":None})
    make_archive(run,protocol,monitor,[*(run/f for f in files),run/"07_executive_findings_report.md",run/"predictions_all.parquet"])
    monitor.update("completed","全部正式任务与结果 ZIP 已校验",
                   workflow={"status":"完成","percent":100},packaging={"status":"已核验","percent":100})
