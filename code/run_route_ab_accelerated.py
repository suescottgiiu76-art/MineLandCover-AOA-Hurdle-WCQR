from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from statistics import median
from threading import current_thread
from zipfile import ZIP_DEFLATED, ZipFile

import route_ab_accelerated_compute as compute
from route_ab_models import REGIONS,SEEDS,np,pd
from route_ab_report import INTERVAL,POINT,draw_figures,paired_bootstrap,summarize
from run_route_ab import ROOT,hash_file,resources,write_json,write_table

RUN=ROOT/"results_route_AB_accelerated"
TRIAL=SEEDS[:5]
SPLITS=tuple((cohort,region,feature) for cohort,features in
             (("snapshot",("core","extended")),("panel",("core",)))
             for region in REGIONS for feature in features)
ROUTES=("A","B")


def read_json(path,default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError,PermissionError):
        return default


def case_key(case):
    return "__".join(map(str,case))


def freeze():
    paths=[*(ROOT/"data").glob("*"),*(ROOT/name for name in ("run_route_ab_accelerated.py",
        "route_ab_accelerated_compute.py","route_ab_report.py","run_route_ab.py","route_ab_models.py",
        "Accelerated_Protocol.md"))]
    provenance={p.relative_to(ROOT).as_posix():hash_file(p) for p in paths if p.is_file()}
    frozen={"files":provenance,"split_keys":[case_key(x) for x in SPLITS],
            "trial_seeds":list(TRIAL),"seed_list":list(SEEDS),"reference_seed":105,
            "route_A":{"cpu_workers":4,"n_jobs":4,"device":"cpu","quantiles":compute.GRID_A.tolist()},
            "route_B":{"gpu_workers":1,"batch_size":2048,"precision":"bfloat16","epochs":24}}
    frozen["scope"]=hashlib.sha256(json.dumps(frozen,sort_keys=True).encode()).hexdigest()
    file=RUN/"frozen_run.json"
    previous=read_json(file)
    if previous is None:
        write_json(file,frozen)
    else:
        assert previous==frozen,"checkpoint protocol differs"
    return frozen


def path_for(route,case,cv=False):
    return RUN/("locked_cv" if cv else "route_parts")/route/(case_key(case)+".json")


def verified(route,case,frozen,cv=False):
    receipt=path_for(route,case,cv)
    val=read_json(receipt)
    if val is None:
        return None
    src=receipt.with_suffix(".npz" if cv else ".parquet")
    if val["scope"]!=frozen["scope"] or hash_file(src)!=val["hash"]:
        raise ValueError(f"checkpoint failed provenance check: {receipt.name}")
    if cv:
        assert val["reference_seed"]==105 and hash_file(receipt.with_suffix(".parquet"))==val["oof_hash"]
    else:
        lock=path_for(route,case[:-1],True)
        assert val["inner_fit_count"]==0 and val["lock_sha256"]==hash_file(lock)
        assert val["seed"]==case[-1]
    return val


class Status:
    def __init__(self,phase,frozen,cases):
        self.phase=phase
        self.scope=frozen["scope"]
        self.cases=cases
        self.start=time.monotonic()
        self.event_rows=[]
        self.health=None
        self.history=[]
        self.last_sample=0.
        self.ack_id=None
        self.count=0
        self.lock_n=0
        self.last=0.

    def event(self,message):
        row=dict(time=time.time(),level="INFO",message=message)
        self.event_rows=(self.event_rows+[row])[-30:]
        with (RUN/"logs"/"training.log").open("a",encoding="utf-8") as file:
            file.write(f'{time.strftime("%Y-%m-%d %H:%M:%S")} {message}\n')

    def publish(self,state,message,flying,done,cv_done,eta=None,workflow=None):
        self.count=len(done)
        self.lock_n=cv_done
        now=time.monotonic()
        if now-self.last_sample>=2.5 or self.health is None:
            self.health=resources()
            self.history=(self.history+[dict(time=time.time(),**self.health)])[-120:]
            self.last_sample=now
        inflight=[(route,kind,case) for route,kind,case in flying.values()]
        gpu=next((x for x in inflight if x[0]=="B"),None)
        cpu_n=sum(x[0]=="A" for x in inflight)
        item=gpu or (inflight[0] if inflight else None)
        active={}
        if item:
            route,kind,case=item
            active={"id":case_key(case),"method":f"Route {route} · "+("锁定 105" if kind=="lock" else "完整源区拟合"),
                    "source":"3 个源区域","target":case[1],"seed":105 if kind=="lock" else case[-1],"state":"running"}
            if route=="B":
                progress=read_json(RUN/"gpu_progress.json",{})
                if progress.get("id","").startswith(case_key(case)):
                    active.update({k:progress[k] for k in ("epoch","epochs","train_loss") if k in progress})
        # Keep the dashboard's fixed six-row display, with the leftmost row representing the most recent completed case.
        recent=list(done)[-1:]
        queued=[case for case in self.cases if case not in done]
        jobs=[{"id":case_key(case),"state":"complete","target":case[1],"source":"三源区域","percent":100}
              for case in recent]
        if active and len(item[2])==4:
            jobs.append({"id":active["id"],"state":"running","target":active["target"],"source":"三源区域"})
        jobs.extend({"id":case_key(case),"state":"waiting","source":"三源区域","target":case[1]}
                    for case in queued if case_key(case)!=active.get("id"))
        control_state="paused" if state in ("paused","awaiting_confirmation") else "running"
        body={
            "project_name":"MineLandCover Route A/B 加速",
            "pipeline":{"scope":self.scope,"state":state,"stage":self.phase,
                        "message":f"{message} · CPU {cpu_n}/4 · GPU {int(bool(gpu))}/1 · 种子 105 锁定 {cv_done}/24"},
            "total_training":{"completed_runs":len(done),"total_runs":len(self.cases),
                              "percent":round(100*len(done)/len(self.cases),3)},
            "current":active,
            "timing":{"elapsed_seconds":now-self.start,"remaining_seconds":eta,
                      "stopped":state in ("completed","failed","awaiting_confirmation")},
            "resources":self.health,
            "detail":{"jobs":jobs[:6],"events":self.event_rows,"hardware":self.health,"history":self.history,
                      "epochs":[{"epoch":active["epoch"],"source_loss":active["train_loss"]}]
                      if "epoch" in active else []},
            "control":{"state":control_state,"ack_id":self.ack_id,
                       "message":"前 5 种子已冻结，等待聊天确认后运行其余 15 个种子" if state=="awaiting_confirmation"
                       else "并行任务已保存，等待继续" if state=="paused" else ""},
        }
        if workflow:body["workflow"]=workflow
        write_json(RUN/"state.json",body)
        self.last=now


def prior_receipts(frozen,cases):
    completed={route:{} for route in ROUTES}
    locked={route:{} for route in ROUTES}
    for route in ROUTES:
        for split in SPLITS:
            entry=verified(route,split,frozen,True)
            if entry is not None: locked[route][split]=entry
        for case in cases:
            entry=verified(route,case,frozen)
            if entry is not None: completed[route][case]=entry
    return completed,locked


def run_batch(status,frozen,cases):
    done_route,locked=prior_receipts(frozen,cases)
    scope=frozen["scope"]
    queues={}
    for route in ROUTES:
        queues[route]=deque([("lock",case) for case in SPLITS if case not in locked[route]]+
                             [("external",case) for case in cases if case not in done_route[route]])
    done={case:None for case in cases if all(case in done_route[r] for r in ROUTES)}
    locked_n=lambda:sum(len(x) for x in locked.values())
    status.event(f"正式波 {status.phase}: CPU 4 进程 × 4 线程；GPU 1 进程。已核验 {len(done)} 个检查点。")
    status.publish("running","正在启动独立 CPU/GPU 工作进程",{},done,locked_n())
    outstanding={}
    caps={"A":4,"B":1}
    context=mp.get_context("spawn")
    stop_request=None

    def eta():
        remaining=[]
        for route in ROUTES:
            past=[v["seconds"] for v in done_route[route].values()]
            if len(past)<3:
                return None
            remain=(sum(1 for k,_ in queues[route] if k=="external")+
                    sum(1 for r,k,_ in outstanding.values() if r==route and k=="external"))
            remaining.append(median(past)*remain/caps[route])
        return max(remaining)

    with ProcessPoolExecutor(4,mp_context=context,initializer=compute.init,initargs=(str(ROOT),"A")) as cpu, \
         ProcessPoolExecutor(1,mp_context=context,initializer=compute.init,initargs=(str(ROOT),"B")) as gpu:
        pools={"A":cpu,"B":gpu}
        while outstanding or any(queues.values()):
            req=read_json(RUN/"control.json",{})
            if req.get("id") and req["id"]!=status.ack_id:
                if req.get("action")=="pause":
                    stop_request=req
                elif req.get("action")=="resume" and stop_request:
                    stop_request=None
                    status.ack_id=req["id"]
                    status.event("监控：继续派发 CPU/GPU 任务")
            if stop_request and not outstanding:
                status.ack_id=stop_request["id"]
                if time.monotonic()-status.last>=2:
                    status.publish("paused","CPU/GPU 已到安全边界",outstanding,done,locked_n())
                time.sleep(.5)
                continue
            if not stop_request:
                for route,pool in pools.items():
                    active=sum(r==route for r,_,_ in outstanding.values())
                    while queues[route] and active<caps[route]:
                        kind,case=queues[route][0]
                        if kind=="external" and case[:-1] not in locked[route]:
                            break
                        queues[route].popleft()
                        target=compute.lock_cv if kind=="lock" else compute.fit_external
                        future=pool.submit(target,route,*case,scope)
                        outstanding[future]=(route,kind,case)
                        active+=1
            if time.monotonic()-status.last>=2:
                state="running" if not stop_request else "pausing"
                status.publish(state,"保存中的任务完成后暂停" if stop_request else "并行运行中",
                               outstanding,done,locked_n(),eta())
            if not outstanding:
                if not any(queues.values()):
                    break
                raise RuntimeError("queue dependency unsatisfied")
            ready,_=wait(outstanding,timeout=.7,return_when=FIRST_COMPLETED)
            for task in ready:
                route,kind,case=outstanding.pop(task)
                result=task.result()
                if kind=="lock":
                    locked[route][case]=result
                    status.event(f'Route {route} 锁定 {case_key(case)}，105 × 5 折，{result["seconds"]:.1f}s')
                else:
                    done_route[route][case]=result
                    if all(case in done_route[r] for r in ROUTES) and case not in done:
                        done[case]=None
                        status.event(f"外测已冻结 {len(done)}/{len(cases)} · {case_key(case)}")
    assert len(done)==len(cases) and locked_n()==24
    return done,done_route,locked


def validation(cases,frozen):
    all_rows=[]
    for case in cases:
        county,region,feature,seed=case
        parts=[]
        for route in ROUTES:
            m=verified(route,case,frozen)
            path=path_for(route,case).with_suffix(".parquet")
            d=pd.read_parquet(path)
            assert len(d)==m["rows"] and set(d.seed)=={seed}
            assert set(d.region)=={region} and set(d.cohort)=={county} and set(d.feature_group)=={feature}
            assert np.isfinite(d[["y","y_pred","lower90","upper90"]]).all(axis=None)
            assert (d.lower90<=d.upper90).all()
            assert set(d[d.model=="Route"+route].variant)==set(compute.VARIANTS)
            assert not d.duplicated(["record_id","target_year","model","variant"]).any()
            keys=d[["record_id","target_year","y"]].drop_duplicates().sort_values(["record_id","target_year"]).reset_index(drop=True)
            if parts:
                assert keys.equals(previous)
            previous=keys
            parts.append(d)
        all_rows.extend(parts)
    return pd.concat(all_rows,ignore_index=True)


def table_for(d):
    summary,seeds=summarize(d.assign(target_year=0))
    panel=d[d.cohort.eq("panel")]
    time_summary,time_seeds=summarize(panel)
    return pd.concat([summary,time_summary],ignore_index=True),pd.concat([seeds,time_seeds],ignore_index=True)


def comparison(table):
    mask=(table.region=="MACRO")&(table.target_year==0)&(table.variant.isin(["full","baseline"]))
    rows=table[mask].sort_values(["cohort","feature_group","MAE_mean"])
    lines=["| 队列 | 特征 | 方法 | MAE | 相对 H5 改善 | 总覆盖 | 正值覆盖 | IS90 |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows.itertuples():
        lines.append(f"| {r.cohort} | {r.feature_group} | {r.model} | {r.MAE_mean:.6f} | "
                     f"{r.vs_H5_MAE_improvement_pct:.2f}% | {r.coverage_mean:.2%} | "
                     f"{r.coverage_positive_mean:.2%} | {r.IS90_mean:.6f} |")
    return "\n".join(lines)


def finalize(phase,status,frozen,cases,done,route_reports,locked):
    status.publish("frozen_evaluation","校验逐记录外测与固定锁版本",{},done,24)
    d=validation(cases,frozen)
    table,seeds=table_for(d)
    spent=time.monotonic()-status.start
    parts_a=sum(x["seconds"] for x in route_reports["A"].values())
    parts_b=sum(x["seconds"] for x in route_reports["B"].values())
    planning=max(parts_a/4,parts_b)
    future_est=(20/5-1)*planning if phase=="trial" else None
    reality={"phase":phase,"jobs":len(cases),"prediction_rows":len(d),"elapsed_seconds":spent,
             "reference_lock_units":24,"cv_reference_seed":105,"external_fit_inner_cv_count":0,
             "scope":frozen["scope"],"A_total_worker_seconds":parts_a,"B_total_worker_seconds":parts_b,
             "estimated_additional_seconds":future_est,"torch":compute.torch.__version__,"cuda":compute.torch.version.cuda}
    if phase=="trial":
        write_table(RUN/"Quick_Comparison_5Seeds.csv",table)
        write_table(RUN/"Quick_SeedMetrics_5Seeds.csv",seeds)
        lines=["# Route A/B 加速版　前 5 种子快速对比","",
            "外测种子 [11, 23, 37, 41, 53]。种子 105 只生成源区五折选参与校准锁。",
            f"60 个外测组合，{len(d):,} 行预测。首波计算及核验 {spent:.1f} 秒，另 15 种子按已测吞吐粗估 {future_est:.1f} 秒。",
            "15 分钟按两波实际计算与核验计时，等确认的时段单列。","",comparison(table),"",
            "所有快速表均来自五个外测种子；完整 20 种子的置信区间仍待第二波。"]
        (RUN/"Quick_Comparison_5Seeds.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        write_json(RUN/"trial_receipt.json",reality)
        status.event("前五个种子已核验输出。其余 15 个种子尚未提交。")
        status.publish("awaiting_confirmation","前 5 种子已冻结，等待确认",{},done,24,
                       workflow={"status":"等待确认","percent":100})
        return
    assert len(cases)==240
    trial=read_json(RUN/"trial_receipt.json")
    reality["cumulative_compute_seconds"]=spent+trial["elapsed_seconds"]
    groups=["cohort","feature_group","model","target_year","region","estimand"]
    rr=table[table.model.isin(["RouteA","RouteB"])].copy()
    full=rr[rr.variant.eq("full")]
    ab=rr.merge(full[groups+["MAE_mean","coverage_mean","IS90_mean"]],on=groups,suffixes=("_variant","_full"),validate="many_to_one")
    for name in ("MAE_mean","coverage_mean","IS90_mean"):
        ab["delta_"+name]=ab[name+"_variant"]-ab[name+"_full"]
    data={
        "01_point_prediction_summary.csv":table[table.cohort.eq("snapshot")][[c for c in table if not any(c.startswith(k+"_") for k in INTERVAL)]],
        "02_interval_calibration_summary.csv":table[[c for c in table if not any(c.startswith(k+"_") for k in POINT)]],
        "03_paired_block_bootstrap_95ci.csv":paired_bootstrap(d),
        "04_panel_44425_spacetime_summary.csv":table[table.cohort.eq("panel")],
        "05_ablation_study.csv":ab,"All_Seed_Regional_Metrics.csv":seeds,"predictions_all.parquet":d,
    }
    for filename,tab in data.items():
        write_table(RUN/filename,tab)
    draw_figures(RUN,table)
    (RUN/"07_executive_findings_report.md").write_text(
        "# Route A/B 加速版　20 种子冻结结果\n\n"+comparison(table)+
        "\n\n所有运行仅采用种子 105 的锁定校准，面板评价为回顾性区域×时间双留出。\n",encoding="utf-8")
    reality["full_elapsed_through_reports_seconds"]=time.monotonic()-status.start+trial["elapsed_seconds"]
    write_json(RUN/"06_runtime_and_hardware_log.json",reality)
    status.publish("packaging","生成并核验完整结果 ZIP",{},done,24)
    output=RUN/"MineLandCover_RouteAB_Accelerated_Results.zip"
    tmp=output.with_suffix(".zip.tmp")
    entries={p.relative_to(RUN).as_posix():p for p in RUN.glob("*") if p.is_file() and
             p.name not in ("state.json","control.json","gpu_progress.json",output.name,tmp.name,"archive_receipt.json")}
    for sub in ("locked_cv","figures","logs"):
        entries.update({p.relative_to(RUN).as_posix():p for p in (RUN/sub).rglob("*") if p.is_file()})
    for name in frozen["files"]:
        if not name.startswith("data/"):
            entries["code/"+name]=ROOT/name
    index={name:hash_file(p) for name,p in entries.items()}
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=3) as z:
        for name,p in entries.items():z.write(p,name)
        z.writestr("MANIFEST_SHA256.json",json.dumps(index,ensure_ascii=False))
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        for name,h in index.items():
            with z.open(name) as f: assert hashlib.file_digest(f,"sha256").hexdigest()==h
    tmp.replace(output)
    write_json(RUN/"archive_receipt.json",{"all_members_sha256_verified":True,"scope":frozen["scope"],
        "elapsed_compute_including_packaging_seconds":time.monotonic()-status.start+trial["elapsed_seconds"],
        "selected":[{"path":output.name,"bytes":output.stat().st_size,"sha256":hash_file(output)}]})
    status.publish("completed","20 个种子与 ZIP 已核验",{},done,24)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--phase",choices=("trial","remaining"),default="trial")
    args=parser.parse_args()
    if args.phase=="remaining":
        assert (RUN/"trial_receipt.json").is_file(),"first five seeds must be validated before continuing"
    for relative in ["logs",*(f"{phase}/{route}" for phase in ("locked_cv","route_parts") for route in ROUTES)]:
        (RUN/relative).mkdir(parents=True,exist_ok=True)
    frozen=freeze()
    if args.phase=="remaining":
        assert read_json(RUN/"trial_receipt.json")["scope"]==frozen["scope"]
    seeds=TRIAL if args.phase=="trial" else SEEDS
    cases=tuple(split+(seed,) for seed in seeds for split in SPLITS)
    status=Status("前 5 种子" if args.phase=="trial" else "完整 20 种子",frozen,cases)
    try:
        done,report,locked=run_batch(status,frozen,cases)
        finalize(args.phase,status,frozen,cases,done,report,locked)
    except BaseException as error:
        status.event(f"ERROR {error!r}")
        done,locked=prior_receipts(frozen,cases)
        merged={case:None for case in cases if all(case in done[r] for r in ROUTES)}
        status.publish("failed",str(error),{},merged,sum(len(x) for x in locked.values()))
        raise


if __name__=="__main__":
    main()
