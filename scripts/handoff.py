"""Preview, run and verify the 2+1 GPU plan. Does not provision or shut down machines."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from prepare import ROOT, AUDIT, DATASETS, check_code

RUNS = ROOT / "runs"
HOURS = {"A": 8, "B": 9.5}
SPLIT = {"BA": "beeradvocate_r", "Kion": "kion_r", "ML20": "ml_20m"}
TZ = timezone(timedelta(hours=8))


def jobs():
    with (ROOT / "jobs.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for j in rows:
        j["tag"] = "{group}-{model}-{seed}-".format(**j) + f"{int(j['attempt']):02d}"
    if len(set(j["tag"] for j in rows)) != len(rows):
        raise ValueError("Duplicate run ID in jobs.csv")
    return rows


def commands(j):
    cmd = ["scripts/paper_experiment.py", "--group", j["group"], j["model"],
           "--workers", j["workers"], "--seed", j["seed"], "--attempt", j["attempt"]]
    return [cmd, ["scripts/paper_verify.py", j["tag"]], ["scripts/paper_metrics.py", j["tag"]]]


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def status(j):
    folder = RUNS / j["tag"]
    if not folder.exists():
        return "pending", {}
    try:
        m = read(folder / "status.json")
        if m.get("status") != "complete" or m.get("smoke") or not m.get("checkpoint_verified"):
            return "incomplete", {}
        if (m["id"], m["dataset"], m["model"], m["seed"], m["scheme"]) != (
                j["tag"], SPLIT[j["group"]], j["model"], int(j["seed"]), "time_split"):
            return "mismatch", {}
        v = read(folder / "reloaded.json")
        c = read(folder / "metric_check.json")
        if not (v["verified"] and v["same_ranked_list"] and v["best_epoch"] == m["best_epoch"]
                and c["max_abs_error"] < 1e-10):
            return "invalid", {}
        return ("partial" if m["budget_stop"] else "verified"), c["independent"]
    except (OSError, ValueError, KeyError, TypeError):
        return "incomplete", {}


def summary(rows):
    by_model = {}
    main = 0
    for j in rows:
        state, scores = status(j)
        print(j["tag"], state, scores, flush=True)
        if state == "verified":
            if j["kind"] == "main":
                main += 1
            else:
                by_model[j["model"], j["seed"]] = scores
    print("New main runs verified on this filesystem:", main)
    paired = sorted({s for m, s in by_model if ("B", s) in by_model and ("C", s) in by_model})
    print("Paired BA seeds:", paired)
    for key in ("ndcg@10", "coverage@10"):
        if not paired:
            break
        b, c = ([by_model[m, s][key] for s in paired] for m in ("B", "C"))
        print(key, "C minus B", [x-y for x, y in zip(c, b)])
        if len(paired) > 1:
            for name, values in [("B", b), ("C", c)]:
                print(key, name, "mean", statistics.mean(values), "sample sd", statistics.stdev(values))


def run_one(j, card, fit_until):
    tag = j["tag"]
    state, _ = status(j)
    if state == "verified":
        print(tag, "already verified", flush=True)
        return True
    if state != "pending":
        raise RuntimeError(f"{tag} exists ({state}); inspect first and increment attempt in jobs.csv for a fresh run")
    if time.time() >= fit_until:
        print(tag, "no training time left", flush=True)
        return False
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(card), ESASREC_FIT_UNTIL=str(fit_until),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONHASHSEED=j["seed"], CUBLAS_WORKSPACE_CONFIG=":4096:8")
    print("Starting", tag, "GPU", card, flush=True)
    with (ROOT / "logs" / (tag+".log")).open("a", encoding="utf8") as log:
        for cmd in commands(j):
            subprocess.run([sys.executable, "-u", *cmd], cwd=ROOT, env=env, stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    state, _ = status(j)
    print(tag, state, flush=True)
    return state == "verified"


def execute(host, rows, off):
    if sys.flags.optimize or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Assertions must remain enabled")
    check_code()
    for name in DATASETS[host]:
        stem = "audit" if name == "beeradvocate_r" else name+"_time_split"
        if not (AUDIT / (stem+".json")).is_file():
            raise RuntimeError(f"Run python scripts/prepare.py {host} first")
    if not 1800 < off - time.time() <= HOURS[host] * 3600:
        raise ValueError("Deadline must leave >30 minutes and fit the host time limit")
    import torch
    if torch.cuda.device_count() < (2 if host == "A" else 1):
        raise RuntimeError("Wrong GPU count. Check the instance and CUDA_VISIBLE_DEVICES.")
    (ROOT / "logs").mkdir(exist_ok=True)
    fit_until = off - 1800
    print("Stop training by", datetime.fromtimestamp(fit_until, TZ), "Use platform shutdown timer!", flush=True)
    core = [j for j in rows if j["kind"] == "main"]
    repeat = [j for j in rows if j["kind"] == "stability"]
    ok = True
    with ThreadPoolExecutor(max_workers=len(core)) as ex:
        running = {ex.submit(run_one, j, j["card"], fit_until): j for j in core}
        for future in as_completed(running):
            item = running[future]
            try:
                done = future.result()
            except Exception as exc:
                print(item["tag"], "failed:", exc, flush=True)
                done = False
            ok = ok and done
            if repeat and done:
                # Keep both variants of all three seeds on a single GPU.
                for k in range(0, len(repeat), 2):
                    pair = repeat[k:k+2]
                    if all(status(j)[0] == "verified" for j in pair):
                        continue
                    if fit_until - time.time() < 20 * 60:
                        print("Less than 20 minutes for another pair; deferring", flush=True)
                        ok = False
                        break
                    try:
                        if not all(run_one(j, item["card"], fit_until) for j in pair):
                            ok = False
                            break
                    except Exception as exc:
                        print("BA failed:", exc, flush=True)
                        ok = False
                        break
                repeat = []
    summary(rows)
    if not ok:
        raise SystemExit("Partial or failed runs. See logs/ and runs/. Check instance shutdown.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run", "summary"])
    p.add_argument("host", nargs="?", choices=["A", "B"])
    p.add_argument("--off", help="Planned power-off in UTC+8, YYYY-MM-DDTHH:MM")
    a = p.parse_args()
    rows = [j for j in jobs() if a.host is None or j["host"] == a.host]
    if a.action == "summary":
        summary(rows)
    elif a.action == "plan":
        for j in rows:
            print(j["host"], j["card"], j["tag"], status(j)[0], "python", *commands(j)[0])
    else:
        if not a.host or not a.off:
            p.error("run requires a host and --off; set AutoDL's shutdown timer separately")
        off = datetime.strptime(a.off, "%Y-%m-%dT%H:%M").replace(tzinfo=TZ)
        execute(a.host, rows, int(off.timestamp()))


if __name__ == "__main__":
    main()
