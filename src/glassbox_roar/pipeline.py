"""Resumable, parallel scheduler for the full experiment.

Each step is a `glassbox-roar` subprocess with dependencies. GPU training jobs share `gpu_jobs` slots;
LightGBM and mask writing have their own slots. Ready jobs start in priority order (fold, then stage), so
earlier folds finish first. Every command skips work that is already complete, so rerunning resumes.
"""
from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .config import load_config
from .selection import LABEL_SELECTORS

SLOTS = {"gpu": None, "lightgbm": 1, "masks": 2, "cpu": 2}


@dataclass
class Job:
    name: str
    args: list[str]
    slot: str
    deps: list[str] = field(default_factory=list)
    process: subprocess.Popen | None = None
    status: str = "waiting"


def selector_of(arm: str) -> str | None:
    source = arm.removeprefix("maskonly_")
    return None if source in ("full", "evee") else source.rsplit("_", 1)[0]


def build_jobs(config: dict, folds: list[int]) -> list[Job]:
    exp = config["experiment"]
    jobs: list[Job] = []
    for f in folds:
        p = f"f{f}:"
        fold = ["--fold", str(f)]
        jobs.append(Job(p + "prepare", ["prepare", *fold], "cpu"))
        dep = [p + "prepare"]
        jobs.append(Job(p + "full", ["train", "--arm", "full", *fold], "gpu", dep))
        for kind in LABEL_SELECTORS:
            jobs.append(Job(p + f"selector:{kind}", ["selector", "--kind", kind, *fold], "gpu", dep))
        jobs.append(Job(p + "lightgbm", ["lightgbm", *fold], "lightgbm", dep))
        model_job = {"glassbox": p + "full", "treeshap": p + "lightgbm",
                     **{k: p + f"selector:{k}" for k in LABEL_SELECTORS}}
        arms = exp["value_arms"] + ["maskonly_" + a for a in exp["maskonly_arms"]]
        selectors = sorted({s for s in map(selector_of, arms) if s})
        for s in selectors:
            jobs.append(Job(p + f"masks:{s}", ["masks", "--selectors", s, *fold], "masks",
                            [model_job.get(s, p + "prepare")]))
        students = []
        for replicate, names in ((1, arms), (2, exp["replicate_arms"])):
            for arm in names:
                if replicate == 1 and arm == "full":
                    continue
                name = p + arm + ("" if replicate == 1 else f":replicate_{replicate}")
                s = selector_of(arm)
                jobs.append(Job(name, ["train", "--arm", arm, "--replicate", str(replicate), *fold], "gpu",
                                [p + f"masks:{s}"] if s else dep))
                students.append(name)
        jobs.append(Job(p + "evaluate", ["evaluate", *fold], "cpu", [p + "full", *students]))
        jobs.append(Job(p + "valueswap", ["valueswap", *fold], "cpu", students))
    jobs.append(Job("summarize", ["summarize", "--folds", *map(str, folds)], "cpu",
                    [f"f{f}:{step}" for f in folds for step in ("evaluate", "valueswap")]))
    return jobs


def run_pipeline(args) -> None:
    config = load_config(args.config, args.data_root)
    folds = args.folds or config["experiment"]["folds"]
    slots = dict(SLOTS, gpu=args.gpu_jobs or config["experiment"]["gpu_jobs"])
    jobs = build_jobs(config, folds)
    by_name = {j.name: j for j in jobs}
    logs = args.out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    common = ["--config", str(args.config), "--out", str(args.out)]
    if args.data_root:
        common += ["--data-root", str(args.data_root)]

    def log(message: str) -> None:
        print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)

    log(f"{len(jobs)} jobs over folds {folds}; slots {slots}")
    while True:
        for job in jobs:
            if job.status == "running" and job.process.poll() is not None:
                job.status = "done" if job.process.returncode == 0 else "failed"
                log(f"{job.status:7s} {job.name}" + ("" if job.status == "done" else f" (see {logs})"))
        for job in jobs:
            if job.status == "waiting" and any(by_name[d].status == "failed" for d in job.deps):
                job.status = "failed"
                log(f"skipped {job.name}: a dependency failed")
        busy = {s: sum(j.status == "running" and j.slot == s for j in jobs) for s in slots}
        for job in jobs:
            if (job.status == "waiting" and busy[job.slot] < slots[job.slot]
                    and all(by_name[d].status == "done" for d in job.deps)):
                path = logs / (job.name.replace(":", "_") + ".log")
                job.process = subprocess.Popen(
                    [sys.executable, "-m", "glassbox_roar.cli", *job.args, *common],
                    stdout=path.open("a"), stderr=subprocess.STDOUT)
                job.status = "running"
                busy[job.slot] += 1
                log(f"started {job.name}")
        if all(j.status in ("done", "failed") for j in jobs):
            break
        time.sleep(10)
    failed = [j.name for j in jobs if j.status == "failed"]
    log("finished" + (f"; failed: {', '.join(failed)}" if failed else " with no failures"))
    if failed:
        sys.exit(1)
