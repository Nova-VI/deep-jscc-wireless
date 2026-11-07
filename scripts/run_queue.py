"""Run training (priority 1) and Kodak evaluation (priority 2) in dependency order.

A job is finished when its `done_when` path exists (train: runs/<name>/done.json, evaluation:
the result CSV, written atomically). Interrupted jobs resume (training restarts from
ckpt_last.pt). Each job's output is written to logs/<job id>.log.
"""

from __future__ import annotations

import argparse
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", default=str(ROOT / "jobs" / "experiments.yaml"))
    ap.add_argument("--max-priority", type=int, default=1)
    ap.add_argument("--min-priority", type=int, default=0)
    ap.add_argument("--match", default="", help="substring filter on job ids")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--gpu-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed job")
    args = ap.parse_args()

    jobs = yaml.safe_load(open(args.queue))
    selected = [j for j in jobs
                if args.min_priority <= j["priority"] <= args.max_priority
                and args.match in j["id"]
                and not (args.cpu_only and j["gpu"]) and not (args.gpu_only and not j["gpu"])]
    selected.sort(key=lambda j: j["priority"])  # stable: keeps the generated order inside a level
    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    failed, ran = [], 0
    for j in selected:
        done = j.get("done_when")
        if done and (ROOT / done).exists():
            print(f"[done] P{j['priority']} {j['id']}")
            continue
        print(f"[run ] P{j['priority']} {j['id']}: {j['cmd']}", flush=True)
        if args.dry_run:
            continue
        log_path = logs / (re.sub(r"[^A-Za-z0-9_.-]+", "_", j["id"]) + ".log")
        start = time.time()
        cmd = shlex.split(j["cmd"])
        if cmd[0] == "python":
            cmd[0] = sys.executable
        with open(log_path, "a") as log:
            log.write(f"\n===== {time.ctime()} {cmd}\n")
            log.flush()
            proc = subprocess.Popen(cmd, shell=False, cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                log.write(line)
                log.flush()
                sys.stdout.write("       " + line)
            code = proc.wait()
        ran += 1
        mins = (time.time() - start) / 60
        if code != 0:
            print(f"[FAIL] {j['id']} (exit {code}, {mins:.1f} min) -> see {log_path}", flush=True)
            failed.append(j["id"])
            if not args.keep_going:
                break
        else:
            print(f"[ ok ] {j['id']} ({mins:.1f} min)", flush=True)
    print(f"\n{ran} job(s) run, {len(failed)} failed{': ' + ', '.join(failed) if failed else ''}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
