from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import pandas as pd
import psutil

import route_ab_catboost as cb
from route_ab_accelerated_compute import hash_file
from route_ab_models import SEEDS
from route_ab_final_report import finalize
from run_route_ab import ROOT,resources,write_json
from run_route_ab_accelerated import SPLITS,read_json

BASE=ROOT/"results_route_AB_accelerated"
OUT=ROOT/"results_route_AB_final"
ALL=tuple(s+(k,) for k in SEEDS for s in SPLITS)


class Monitor:
    def __init__(self,t,scope,total):
        self.started=t
        self.scope=scope
        self.events=[]
        self.history=[]
        self.last=0
        self.total=total
        self.valid=[]
        self.active={}
        self.locked=0

    def event(self,msg):
        self.events=(self.events+[{"time":time.time(),"level":"INFO","message":msg}])[-30:]
        with (OUT/"logs"/"training.log").open("a",encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")

    def publish(self,state,msg):
        base=read_json(BASE/"state.json",{})
        b=base.get("total_training",{}).get("completed_runs",0)
        if time.monotonic()-self.last>2 or not self.history:
            self.history=(self.history+[dict(time=time.time(),**resources())])[-120:]
            self.last=time.monotonic()
        h=self.history[-1]
        done_n=len(self.valid)
        active=next(iter(self.active.values()),None)
        queue=[]
        if self.valid:
            last=self.valid[-1]
            queue.append(dict(id=cb.key_for(*last),state="complete",percent=100,source="三源区域",target=last[1]))
        for kind,case in self.active.values():
            queue.append(dict(id=cb.key_for(*case),state="running",source="三源区域",target=case[1]))
        for case in ALL:
            if len(queue)>=6:break
            if case not in self.valid and not any(t[1]==case for t in self.active.values()):
                queue.append(dict(id=cb.key_for(*case),state="waiting",source="三源区域",target=case[1]))
        label=f"{msg} · XGB / Route B {b}/240 · CatBoost锁定 {self.locked}/12 · CatBoost外测 {done_n}/240"
        data={"project_name":"MineLandCover Route A/B 终稿",
            "pipeline":{"state":state,"stage":"20 种子","scope":self.scope,"message":label},
            "current":({"id":cb.key_for(*active[1]),"state":"running","source":"3 个源区域","target":active[1][1],
                       "seed":105 if active[0]=="lock" else active[1][-1],"method":"CatBoost CPU"}
                       if active else base.get("current",{})),
            "total_training":{"completed_runs":b+done_n,"total_runs":self.total,
                              "percent":round(100*(b+done_n)/self.total,3)},
            "timing":{"elapsed_seconds":time.monotonic()-self.started,"stopped":state in ("completed","failed")},
            "resources":h,"detail":{"hardware":h,"history":self.history,"jobs":queue,"events":self.events},
            "control":{"state":"running"},
        }
        write_json(OUT/"state.json",data)


def freeze():
    meta={"base_frozen_run_sha256":hash_file(BASE/"frozen_run.json"),
          "catboost_code_sha256":hash_file(ROOT/"route_ab_catboost.py"),
          "protocol_sha256":hash_file(ROOT/"Final_Comparison_Protocol.md"),
          "seeds":list(SEEDS),"reference_seed":105,"CPU_processes":4,"threads_per_process":4}
    scope=hashlib.sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest()
    meta["scope"]=scope
    initial=read_json(OUT/"frozen_catboost_run.json")
    if initial is None:write_json(OUT/"frozen_catboost_run.json",meta)
    else:assert initial==meta
    return scope


def check_old_state():
    s=read_json(BASE/"state.json",{})
    phase=s.get("pipeline",{}).get("state")
    if phase=="failed":
        raise RuntimeError("XGB/RouteB dependency failed: "+s["pipeline"]["message"])
    return phase


def prepare_capacity(m):
    m.publish("running","排队，等待 XGB 释放 CPU 工作进程")
    while len(list((BASE/"route_parts"/"A").glob("*.json")))<240:
        check_old_state()
        m.publish("running","排队，等待 XGB 释放 CPU 工作进程")
        time.sleep(2)
    while psutil.virtual_memory().available<max(4*2**30,.15*psutil.virtual_memory().total)+3*2**30:
        check_old_state()
        m.publish("running","等待并行所需的 RAM 余量")
        time.sleep(2)
    m.event("XGB 的 240 个 CPU 组合已保存。开始 4×4 线程 CatBoost 队列。")


def train(m,scope):
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context("spawn"),
                             initializer=cb.init,initargs=(str(ROOT),)) as pool:
        for phase,cases in (("lock",SPLITS),("full",ALL)):
            awaiting=iter(cases)
            f=cb.lock_case if phase=="lock" else cb.fit_case
            def dispatch():
                case=next(awaiting,None)
                if case is not None:
                    job=pool.submit(f,*case,scope)
                    m.active[job]=(phase,case)
            for _ in range(4):dispatch()
            while m.active:
                m.publish("running","源区五折锁定" if phase=="lock" else "CatBoost 完整源区拟合")
                completed,_=wait(m.active,timeout=.75,return_when=FIRST_COMPLETED)
                for job in completed:
                    _,case=m.active.pop(job)
                    record=job.result()
                    if phase=="lock":
                        m.locked+=1
                        m.event(f"锁定 {record['key']} 来源种子 105，耗时 {record['seconds']:.1f}s")
                    else:
                        assert record["seed"]==case[-1] and record["inner_fit_count"]==0
                        m.valid.append(case)
                        m.event(f"CatBoost {len(m.valid)}/240 · {record['key']}")
                    dispatch()


def read_predictions(scope):
    all_rows=[]
    for case in ALL:
        fname=cb.key_for(*case)
        path=OUT/"predictions"/(fname+".parquet")
        meta=read_json(path.with_suffix(".json"))
        assert meta["scope"]==scope and meta["hash"]==hash_file(path) and meta["seed"]==case[-1]
        assert meta["source_lock_sha256"]==hash_file(OUT/"locked_cv"/(cb.key_for(*case[:-1])+".json"))
        assert meta["inner_fit_count"]==0
        data=pd.read_parquet(path)
        assert len(data)==meta["rows"]
        assert not data.duplicated(["record_id","target_year","model","variant"]).any()
        all_rows.append(data)
    return pd.concat(all_rows,ignore_index=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--final",action="store_true",required=True)
    args=parser.parse_args()
    assert (BASE/"trial_receipt.json").is_file()
    if (OUT/"archive_receipt.json").is_file():raise SystemExit("A validated final archive already exists.")
    start=time.monotonic()
    for name in ("locked_cv","predictions","logs"):
        (OUT/name).mkdir(parents=True,exist_ok=True)
    scope=freeze()
    monitor=Monitor(start,scope,480)
    try:
        prepare_capacity(monitor)
        train(monitor,scope)
        while not (BASE/"archive_receipt.json").is_file():
            check_old_state()
            monitor.publish("frozen_evaluation","等待上游 XGB 与 Route B 校验")
            time.sleep(2)
        bundle=read_predictions(scope)
        def progress(msg):
            monitor.event(msg)
            monitor.publish("packaging" if "打包" in msg else "reporting",msg)
        finalize(bundle,BASE,OUT,SPLITS,progress,start,scope,
                 lambda msg:monitor.publish("completed",msg))
    except BaseException as e:
        monitor.event(f"ERROR {e!r}")
        monitor.publish("failed",str(e))
        raise


if __name__=="__main__":
    main()
