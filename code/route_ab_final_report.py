from __future__ import annotations

import json
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from route_ab_catboost import BASELINE_NAME, FULL_NAME
from route_ab_models import REGIONS, SEEDS
from route_ab_report import INTERVAL, POINT, error_components, statistics, summarize
from run_route_ab import ROOT, hash_file, write_json, write_table

KEYS=["cohort","feature_group","model","variant","target_year","region","estimand"]
CI_METRICS=POINT+INTERVAL
EXTERNAL_KEYS=["record_id","target_year","block100_id"]


def original_tables(base):
    point=pd.read_csv(base/"01_point_prediction_summary.csv")
    panel=pd.read_csv(base/"04_panel_44425_spacetime_summary.csv")
    interval=pd.read_csv(base/"02_interval_calibration_summary.csv")
    subset=KEYS+[f"{metric}_{s}" for metric in INTERVAL for s in ("mean","std")]
    point=point.merge(interval[subset],on=KEYS,validate="one_to_one")
    return pd.concat([point,panel],ignore_index=True)


def cat_tables(data,base):
    def by_year(f):
        return summarize(f)
    # Attach the same H5 from the frozen corresponding cohort, including the expanded feature cohort.
    table,seed=by_year(data.assign(target_year=0))
    annual,seed_annual=by_year(data[data.cohort.eq("panel")])
    table=pd.concat([table,annual],ignore_index=True).drop(columns=["h5_mae","vs_H5_MAE_improvement_pct"])
    keys=["cohort","target_year","region","estimand"]
    h5=base[base.model.eq("H5")][keys+["MAE_mean"]].rename(columns={"MAE_mean":"h5_mae"})
    table=table.merge(h5,on=keys,validate="many_to_one")
    assert table.h5_mae.notna().all() and (table.seed_count==20).all()
    table["vs_H5_MAE_improvement_pct"]=100*(table.h5_mae-table.MAE_mean)/table.h5_mae
    return table,pd.concat([seed,seed_annual],ignore_index=True)


def block_draws(records,region):
    labels,code=np.unique(records.block100_id.to_numpy(),return_inverse=True)
    k=len(labels)
    rng=np.random.default_rng(np.random.SeedSequence([105,REGIONS.index(region)]))
    ix=rng.integers(0,k,size=(2000,k),dtype=np.int64)
    counts=np.bincount((ix+np.arange(2000)[:,None]*k).ravel(),minlength=2000*k).reshape(2000,k)
    return counts.astype(np.int32),code


def tail_replicates(err, weights, block_code, count):
    ii=np.argsort(err,kind="stable")
    y=err[ii]
    bc=block_code[ii]
    p90=np.empty(len(weights))
    p95=np.empty(len(weights))
    top=np.empty(len(weights))
    for start in range(0,len(weights),128):
        sl=slice(start,start+128)
        mult=weights[sl][:,bc]
        cum=np.cumsum(mult,axis=1,dtype=np.int32)
        n=count[sl]
        for q,answer in ((.90,p90),(.95,p95)):
            rank=(n-1)*q
            j=np.floor(rank).astype(np.int32)
            l=np.argmax(cum>j[:,None],axis=1)
            h=np.argmax(cum>np.ceil(rank)[:,None],axis=1)
            answer[sl]=y[l]+(rank-j)*(y[h]-y[l])
        topn=(n+9)//10
        selected=np.minimum(np.maximum(cum-(n-topn)[:,None],0),mult)
        top[sl]=(selected*y).sum(1)/topn
    return p90,p95,top


def exact_boot_for_model(d,weights,block_code,n):
    scores=[]
    estimates=[]
    y=d.y.to_numpy()
    err,cov,width,is90=error_components(d)
    pos=y>0
    n_b=weights.shape[1]
    block=lambda v: np.bincount(block_code,weights=v,minlength=n_b)
    numer=np.column_stack([block(v) for v in (err,err**2,cov,cov*~pos,cov*pos,width,is90,~pos,pos)])
    sums=weights@numer
    assert (sums[:,7:9]>0).all()
    p90,p95,top=tail_replicates(err,weights,block_code,n)
    reps=np.column_stack([sums[:,0]/n,np.sqrt(sums[:,1]/n),p90,p95,top,
              sums[:,2]/n,sums[:,3]/sums[:,7],sums[:,4]/sums[:,8],sums[:,5]/n,sums[:,6]/n])
    stats=statistics(d)
    return reps,np.array([stats[k] for k in CI_METRICS])


def paired_exact(cases,old,new,progress):
    variants=("no_aoa","no_hurdle_median","no_probability_stratification","no_density_ratio")
    refs=(BASELINE_NAME,"RouteA_XGB","RouteB",*variants)
    numerator={}
    rows=[]
    for cohort,region,feature in cases:
        key="__".join([cohort,region,feature])
        progress(f"配对空间块 Bootstrap · {cohort} / {region} / {feature}")
        aggregates={label:[] for label in refs}
        for seed in SEEDS:
            file=key+"__"+str(seed)+".parquet"
            new_rows=pd.read_parquet(new/"predictions"/file)
            old_a=pd.read_parquet(old/"route_parts"/"A"/file)
            old_b=pd.read_parquet(old/"route_parts"/"B"/file)
            main=new_rows[new_rows.model.eq(FULL_NAME)&new_rows.variant.eq("full")].sort_values(EXTERNAL_KEYS)
            templates={
                BASELINE_NAME:new_rows[new_rows.model.eq(BASELINE_NAME)],
                "RouteA_XGB":old_a[old_a.model.eq("RouteA")&old_a.variant.eq("full")],
                "RouteB":old_b[old_b.model.eq("RouteB")&old_b.variant.eq("full")],
                **{v:new_rows[new_rows.model.eq(FULL_NAME)&new_rows.variant.eq(v)] for v in variants},
            }
            if seed==SEEDS[0]:
                weights,code=block_draws(main,region)
                den=weights@np.bincount(code).astype(np.int32)
                frozen_ids=main[EXTERNAL_KEYS].reset_index(drop=True)
            else:
                assert frozen_ids.equals(main[EXTERNAL_KEYS].reset_index(drop=True))
            q,est=exact_boot_for_model(main,weights,code,den)
            for label,d in templates.items():
                d=d.sort_values(EXTERNAL_KEYS)
                assert frozen_ids.equals(d[EXTERNAL_KEYS].reset_index(drop=True))
                assert np.array_equal(d.y.to_numpy(),main.y.to_numpy())
                if label in ("no_probability_stratification","no_density_ratio"):
                    assert np.array_equal(d.y_pred.to_numpy(),main.y_pred.to_numpy())
                    a,c,w,s=error_components(d)
                    pos=d.y.to_numpy()>0
                    block=lambda v:np.bincount(code,weights=v,minlength=weights.shape[1])
                    m=weights@np.column_stack([block(v) for v in (c,c*~pos,c*pos,w,s,~pos,pos)])
                    qb=q.copy()
                    qb[:,5:]=np.column_stack([m[:,0]/den,m[:,1]/m[:,5],m[:,2]/m[:,6],m[:,3]/den,m[:,4]/den])
                    st=statistics(d)
                    eb=np.array([st[k] for k in CI_METRICS])
                else:
                    qb,eb=exact_boot_for_model(d,weights,code,den)
                aggregates[label].append((q-qb,est-eb))
        for label,acc in aggregates.items():
            boot=np.mean([x for x,_ in acc],axis=0)
            estimate=np.mean([e for _,e in acc],axis=0)
            b=f"{FULL_NAME} / full / {feature} − "+(
                f"{FULL_NAME} / {label} / {feature}" if label in variants else
                f"{label} / {'baseline' if label==BASELINE_NAME else 'full'} / {feature}")
            numerator.setdefault((cohort,b),[]).append((boot,estimate))
            for i,m in enumerate(CI_METRICS):
                ci=np.percentile(boot[:,i],[2.5,97.5])
                rows.append(dict(cohort=cohort,region=region,comparison=b,metric=m,delta=estimate[i],
                                 lower95=ci[0],upper95=ci[1],reps=2000,seed=105,feature_group=feature,
                                 seed_estimand="mean_of_20_seed_metrics"))
    for (cohort,b),acc in numerator.items():
        assert len(acc)==4
        boot=np.mean([x for x,_ in acc],axis=0)
        estimate=np.mean([e for _,e in acc],axis=0)
        for i,m in enumerate(CI_METRICS):
            ci=np.percentile(boot[:,i],[2.5,97.5])
            rows.append(dict(cohort=cohort,region="MACRO",comparison=b,metric=m,delta=estimate[i],
                             lower95=ci[0],upper95=ci[1],reps=2000,seed=105,feature_group=b.split(" / ")[2].split()[0],
                             seed_estimand="mean_of_20_seed_metrics"))
    return pd.DataFrame(rows)


def plot(data,root):
    f=data[data.region.eq("MACRO")&data.target_year.eq(0)&
           data.model.isin(["RouteA_XGB",FULL_NAME,"RouteB",BASELINE_NAME])&
           data.variant.isin(["full","baseline"])].copy()
    f["展示组"]=f.cohort.map({"snapshot":"快照","panel":"面板"})+"·"+f.feature_group.map({"core":"核心","extended":"扩展"})
    write_table(root/"Figure_Final_plot_data.csv",f)
    plt.rcParams.update({"font.family":["Times New Roman","SimSun","DejaVu Serif"],"axes.spines.top":False,
                         "axes.spines.right":False,"axes.grid":True,"grid.alpha":.16,"axes.axisbelow":True})
    order=["快照·核心","快照·扩展","面板·核心"]
    labels={FULL_NAME:"A–CatBoost","RouteA_XGB":"A–XGB","RouteB":"Route B",BASELINE_NAME:"独立 CatBoost-MAE"}
    colors={FULL_NAME:"#0072B2","RouteA_XGB":"#55A4BE","RouteB":"#D86513",BASELINE_NAME:"#67449E"}
    fig,ax=plt.subplots(1,2,figsize=(9,4.3),layout="constrained",sharey=True)
    group_y=np.arange(len(order))
    for j,name in enumerate(labels):
        v=f[f.model.eq(name)].set_index("展示组").reindex(order)
        pos=group_y+(j-1.5)*.14
        ax[0].scatter(v.MAE_mean,pos,color=colors[name],label=labels[name],s=35)
        ax[1].scatter(v.coverage_positive_mean*100,pos,color=colors[name],s=35)
    ax[0].set_yticks(group_y,order)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("平均绝对误差（四区等权）")
    ax[1].set_xlabel("正转换记录覆盖率（%）")
    ax[1].axvline(90,color=".55",ls=":",lw=1)
    ax[0].legend(frameon=False,fontsize=8,loc="upper left",bbox_to_anchor=(0,-.20),ncol=2)
    fig.savefig(root/"Figure_Final_RouteAB.png",dpi=300)
    fig.savefig(root/"Figure_Final_RouteAB.svg")
    plt.close(fig)


def verify_inputs(root,base,d,lock_count):
    full_receipt=json.loads((base/"archive_receipt.json").read_text(encoding="utf-8"))
    assert full_receipt["all_members_sha256_verified"]
    assert int(lock_count)==12 and set(d.seed)==set(SEEDS)
    sizes={"snapshot":8885,"panel":17770}
    for (cohort,feature,seed,model,variant),sample in d.groupby(["cohort","feature_group","seed","model","variant"]):
        assert len(sample)==sizes[cohort] and set(sample.region)==set(REGIONS)
    assert len(d)==4264800 and np.isfinite(d[["y","y_pred","lower90","upper90"]]).all(axis=None)
    return full_receipt


def finalize(data,base,root,cases,progress,started,scope,publish_complete):
    progress("交叉校验冻结外测行数和终稿统计字段")
    old_receipt=verify_inputs(root,base,data,len(list((root/"locked_cv").glob("*.json"))))
    original=original_tables(base)
    add,seeds=cat_tables(data,original)
    rename=lambda t:t.assign(model=t.model.replace({"RouteA":"RouteA_XGB"}))
    final=rename(pd.concat([original,add],ignore_index=True)).sort_values(KEYS)
    assert not final.duplicated(KEYS).any() and (final.seed_count==20).all()
    old_seed=pd.read_csv(base/"All_Seed_Regional_Metrics.csv")
    seed_table=rename(pd.concat([old_seed,seeds],ignore_index=True))
    point=[c for c in final if not any(c.startswith(k+"_") for k in INTERVAL)]
    interval=[c for c in final if not any(c.startswith(k+"_") for k in POINT)]
    fresh=paired_exact(cases,base,root,progress)
    old_boot=pd.read_csv(base/"03_paired_block_bootstrap_95ci.csv")
    old_boot["comparison"]=old_boot.comparison.str.replace("RouteA /","RouteA_XGB /",regex=False)
    old_boot["seed_estimand"]="mean_of_record_scores_across_seeds"
    bootstrap=pd.concat([old_boot,fresh],ignore_index=True)
    variants=final[final.model.isin(["RouteA_XGB",FULL_NAME,"RouteB"])].copy()
    assert set(variants.variant)=={"full","no_aoa","no_hurdle_median","no_probability_stratification","no_density_ratio"}
    cols=[k for k in KEYS if k!="variant"]
    report_metrics=[m+"_mean" for m in POINT+INTERVAL]
    ab=variants[variants.variant.ne("full")].merge(variants[variants.variant.eq("full")][cols+report_metrics],
                        on=cols,suffixes=("_ablation","_full"),validate="many_to_one")
    ref=final[final.model.eq(BASELINE_NAME)][[k for k in cols if k!="model"]+report_metrics]
    ab=ab.merge(ref.rename(columns={c:c+"_matched_CatBoost" for c in report_metrics}),
                on=[k for k in cols if k!="model"],validate="many_to_one")
    for m in report_metrics:
        ab["delta_"+m]=ab[m+"_ablation"]-ab[m+"_full"]
    comparison=fresh[fresh.comparison.str.contains(BASELINE_NAME)&fresh.metric.eq("MAE")].copy()
    comparison["point_non_worse"]=comparison.delta<=0
    comparison["upper_ci_non_worse"]=comparison.upper95<=0
    out={
        "01_point_prediction_summary.csv":final[point],
        "02_interval_calibration_summary.csv":final[interval],
        "03_paired_block_bootstrap_95ci.csv":bootstrap,
        "04_panel_44425_spacetime_summary.csv":final[final.cohort.eq("panel")],
        "05_ablation_study.csv":ab,
        "All_Seed_Regional_Metrics.csv":seed_table,
        "CatBoost_MAE_paired_acceptance.csv":comparison,
        "CatBoost_predictions.parquet":data,
    }
    for name,v in out.items():write_table(root/name,v)
    plot(final,root)
    focus=final[final.region.eq("MACRO")&final.target_year.eq(0)&
                final.variant.isin(["full","baseline"])&final.model.isin(["H5","RouteA_XGB",FULL_NAME,"RouteB",BASELINE_NAME])]
    head=["# Route A/B 20 种子完整结果","",
          "点预测、区间和消融均由冻结外测预测复算。正值覆盖率以正转换记录为分母。区间下界截零后计算宽度与 IS90。",
          "A–CatBoost 改用 CatBoost-MAE 学习点残差，事件、正值分位数和共形端点仍来自原 XGB 分布。两版 Route A 的区间指标相同。","",
          "| 队列 | 特征组 | 模型 | MAE | RMSE | P95 | Top10 MAE | 零值覆盖 | 正值覆盖 | 区间宽度 | IS90 |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in focus.itertuples():
        head.append(f"| {r.cohort} | {r.feature_group} | {r.model} | {r.MAE_mean:.6f} | {r.RMSE_mean:.6f} | "
                    f"{r.P95_mean:.6f} | {r.Top10_MAE_mean:.6f} | {r.coverage_zero_mean:.2%} | "
                    f"{r.coverage_positive_mean:.2%} | {r.mean_width_mean:.6f} | {r.IS90_mean:.6f} |")
    head+=["","## A–CatBoost 对同特征独立 CatBoost-MAE",""]
    for r in comparison[comparison.region.eq("MACRO")].itertuples():
        head.append(f"- {r.cohort} / {r.feature_group}：ΔMAE = {r.delta:+.6f}，95% CI "
                    f"[{r.lower95:+.6f}, {r.upper95:+.6f}]。点估计{'达到' if r.point_non_worse else '未达到'}不弱于标准。")
    head+=["","上界低于或等于零才可在该配对区间下支持不弱于，跨零结果保留不确定性。"]
    (root/"07_executive_findings_report.md").write_text("\n".join(head)+"\n",encoding="utf-8")
    write_json(root/"06_runtime_and_hardware_log.json",{"seeds":list(SEEDS),"final_scope":scope,
        "catboost_prediction_rows":len(data),"route_A_threads":4,"new_branch_cpu_processes":4,
        "old_accelerated_verified_result":old_receipt,"main_last_phase_elapsed_seconds":time.monotonic()-started,
        "reference_seed":105,"bootstrap_replicates":2000})
    progress("打包终稿表、完整逐记录预测与校准证据")
    paths={str(f.name):f for f in root.iterdir() if f.is_file() and f.suffix in (".md",".png",".svg",".csv",".parquet",".json")
           and f.name not in ("state.json","archive_receipt.json","control.json")}
    paths["predictions_XGB_and_RouteB.parquet"]=base/"predictions_all.parquet"
    for current,name in [(base/"locked_cv","frozen_XGB_and_RouteB"),(root/"locked_cv","frozen_CatBoost")]:
        paths.update({name+"/"+f.relative_to(current).as_posix():f for f in current.rglob("*") if f.is_file()})
    paths.update({"code/"+p.name:p for p in ROOT.glob("*.py") if p.name!="01_run_route_AB_rtx5070.py"})
    for name in ("Frozen_Protocol.md","Accelerated_Protocol.md","Final_Comparison_Protocol.md"):
        paths["protocol/"+name]=ROOT/name
    paths["prior/accelerated_frozen_run.json"]=base/"frozen_run.json"
    archive=root/"MineLandCover_RouteAB_Final_20Seeds.zip"
    tmp=archive.with_suffix(".zip.tmp")
    hashes={name:hash_file(p) for name,p in paths.items()}
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in paths.items():
            compress=ZIP_STORED if p.suffix in (".parquet",".npz",".png") else ZIP_DEFLATED
            z.write(p,name,compress_type=compress)
        z.writestr("MANIFEST_SHA256.json",json.dumps(hashes,ensure_ascii=False,indent=2))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        import hashlib
        for name,h in hashes.items():
            with z.open(name) as f: assert hashlib.file_digest(f,"sha256").hexdigest()==h
    tmp.replace(archive)
    receipt={"all_members_sha256_verified":True,"scope":scope,"final_trial_through_archive_seconds":
        time.monotonic()-started+json.loads((base/"trial_receipt.json").read_text(encoding="utf-8"))["elapsed_seconds"],
        "members":len(hashes)+1,
        "selected":[{"path":archive.name,"bytes":archive.stat().st_size,"sha256":hash_file(archive)}]}
    write_json(root/"archive_receipt.json",receipt)
    publish_complete("20 种子与终稿 ZIP 已通过校验")
