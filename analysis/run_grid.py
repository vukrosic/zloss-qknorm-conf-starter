"""Run the rows of a grid file with testbed/train.py on this machine and append one JSON row per run.

    python3 analysis/run_grid.py grid.jsonl runs/new.jsonl [--procs 1] [--threads 2] [--device cpu]

Grid line: {"tag": "...", "args": {train.py flags; "data": "fineweb_v1024" means data/fineweb_v1024}}.
Rows whose tag is already in the output file are skipped, so a second call continues an interrupted one.
Each run gets nice 10 and a 60 s timeout; the row records seconds, and runs over 10 s are reported.
At most 2 train.py processes run on this machine at once, counting other jobs (checked with pgrep).
"""
import argparse, json, os, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def busy():
    # count python processes running a train.py only; shell loops whose command text names train.py do not count
    r = subprocess.run(["pgrep", "-fl", "train.py"], capture_output=True, text=True)
    return sum(1 for l in r.stdout.splitlines()
               if len(l.split()) > 2 and "python" in os.path.basename(l.split()[1]) and l.split()[2].endswith("train.py"))


def argv_of(args):
    out = []
    for k, v in args.items():
        if v is None or k in ("tag", "out", "device", "threads"):
            continue
        if k == "data" and "/" not in str(v):
            v = os.path.join(ROOT, "data", str(v))
        out += ["--" + k, str(v)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("grid"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=1); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--timeout", type=float, default=60)
    a = ap.parse_args()
    jobs = [json.loads(l) for l in open(a.grid) if l.strip()]
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            try:
                done.add(json.loads(l)["tag"])
            except (ValueError, KeyError):
                pass
    todo = [j for j in jobs if j["tag"] not in done]
    print(f"{len(jobs)} rows, {len(done & {j['tag'] for j in jobs})} done, {len(todo)} to run", flush=True)
    running, t0, slow = [], time.time(), []
    while todo or running:
        running = [(p, j, ts) for p, j, ts in running if p.poll() is None]
        while todo and len(running) < a.procs and busy() < 2:
            j = todo.pop(0)
            cmd = ["nice", "-n", "10", sys.executable, os.path.join(ROOT, "testbed", "train.py")] + argv_of(j["args"]) + \
                  ["--tag", j["tag"], "--out", a.out, "--device", a.device, "--threads", str(a.threads)]
            running.append((subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env={**os.environ, "OMP_NUM_THREADS": str(a.threads), "MKL_NUM_THREADS": str(a.threads)}), j, time.time()))
        for p, j, ts in running:
            if time.time() - ts > a.timeout:
                p.kill(); print("timeout:", j["tag"], flush=True)
        time.sleep(0.2)
    rows = {}
    for l in open(a.out) if os.path.exists(a.out) else []:
        try:
            r = json.loads(l); rows[r["tag"]] = r
        except (ValueError, KeyError):
            pass
    slow = [t for t, r in rows.items() if r.get("seconds", 0) > 10 and t in {j["tag"] for j in jobs}]
    print(f"finished in {time.time() - t0:.0f} s; {len(slow)} runs over 10 s{': ' + ', '.join(slow[:5]) if slow else ''}")


if __name__ == "__main__":
    main()
