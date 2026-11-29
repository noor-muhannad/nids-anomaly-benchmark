"""
Anomaly-detection benchmark of the part-2 models on CICFlowMeter and Zeek flows.

    python run_benchmark.py --list
    python run_benchmark.py                          # all runnable models, both sources
    python run_benchmark.py --shard 3 --num-shards 10 --workers 4

Protocol (same for every model and both feature sources):
  1. fit on N_TRAIN_BENIGN benign flows only
  2. alarm threshold = THRESHOLD_PERCENTILE of the scores of N_VAL_BENIGN unseen benign flows
  3. test on N_TEST_BENIGN benign + N_TEST_ATTACK attack flows -> F1, FPR, FNR (+ FNR per attack type)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import csv
import json
import multiprocessing as mp
import time
import traceback
import warnings

import numpy as np
import pandas as pd

import config
from models import MODELS, BY_NAME, Prep

SOURCES = ["cicflowmeter", "zeek"]
ATTACK_TYPES = ["Bot", "PortScan", "DDoS"]
COLUMNS = (["source", "model", "family", "status", "F1", "FPR", "FNR", "precision", "recall",
            "threshold", "fit_sec", "score_sec", "n_train", "n_test_benign", "n_test_attack"]
           + [f"FNR_{t}" for t in ATTACK_TYPES] + [f"n_{t}" for t in ATTACK_TYPES] + ["note", "error"])


# ------------------------------------------------------------------ data splits
def make_split(source):
    df = pd.read_parquet(config.FEATURES / f"{source}.parquet")
    rs = np.random.RandomState(config.SEED)
    feats = [c for c in df.columns if c not in ("window", "attack_type")]
    ben = df[df.attack_type == "Benign"]
    att = df[df.attack_type != "Benign"]
    need = config.N_TRAIN_BENIGN + config.N_VAL_BENIGN + config.N_TEST_BENIGN
    ben = ben.sample(n=min(need, len(ben)), random_state=rs)
    n_tr = int(len(ben) * config.N_TRAIN_BENIGN / need)
    n_va = int(len(ben) * config.N_VAL_BENIGN / need)
    tr, va, te_b = ben.iloc[:n_tr], ben.iloc[n_tr:n_tr + n_va], ben.iloc[n_tr + n_va:]
    # attacks: equal share per type, the remainder filled from the types that have more
    types = [t for t in ATTACK_TYPES if (att.attack_type == t).any()]
    quota, parts, left = config.N_TEST_ATTACK // max(1, len(types)), [], config.N_TEST_ATTACK
    for t in sorted(types, key=lambda t: (att.attack_type == t).sum()):
        g = att[att.attack_type == t]
        k = min(len(g), max(quota, left // max(1, len(types) - len(parts))))
        parts.append(g.sample(n=k, random_state=rs)); left -= k
    te_a = pd.concat(parts) if parts else att.iloc[:0]
    te = pd.concat([te_b, te_a])
    return (tr[feats].values.astype(np.float32), va[feats].values.astype(np.float32),
            te[feats].values.astype(np.float32), te.attack_type.values)


# ------------------------------------------------------------------ one model, one source (child process)
def _worker(source, name, q):
    warnings.filterwarnings("ignore")
    _, family, spec = BY_NAME[name]
    out = {}
    try:
        Xtr, Xva, Xte, yte = make_split(source)
        prep = Prep().fit(Xtr)
        view = getattr(prep, spec["view"])
        Vtr, Vva, Vte = view(Xtr), view(Xva), view(Xte)
        t0 = time.perf_counter()
        score = spec["fn"](Vtr, config.SEED)
        out["fit_sec"] = time.perf_counter() - t0
        if getattr(spec["fn"], "note", None):
            out["note"] = spec["fn"].note
        sva = np.asarray(score(Vva), dtype=float)
        t0 = time.perf_counter()
        ste = np.asarray(score(Vte), dtype=float)
        out["score_sec"] = time.perf_counter() - t0
        if not np.isfinite(sva).any():
            raise RuntimeError("model returned no finite scores")
        big = np.nanmax(np.abs(np.concatenate([sva[np.isfinite(sva)], ste[np.isfinite(ste)]]))) * 10 + 1
        sva = np.nan_to_num(sva, nan=big, posinf=big, neginf=-big)
        ste = np.nan_to_num(ste, nan=big, posinf=big, neginf=-big)
        thr = float(np.percentile(sva, config.THRESHOLD_PERCENTILE))
        pred = ste > thr
        att = yte != "Benign"
        tp, fp = int((pred & att).sum()), int((pred & ~att).sum())
        fn, tn = int((~pred & att).sum()), int((~pred & ~att).sum())
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        out.update(F1=2 * prec * rec / max(prec + rec, 1e-12), FPR=fp / max(fp + tn, 1),
                   FNR=fn / max(fn + tp, 1), precision=prec, recall=rec, threshold=thr,
                   n_train=len(Xtr), n_test_benign=int((~att).sum()), n_test_attack=int(att.sum()))
        for t in ATTACK_TYPES:
            m = yte == t
            out[f"n_{t}"] = int(m.sum())
            out[f"FNR_{t}"] = float((~pred[m]).mean()) if m.any() else np.nan
        out["status"] = "ok"
    except ImportError as e:
        out = {"status": "library_missing", "error": str(e)[:200]}
    except Exception as e:
        out = {"status": "error", "error": f"{type(e).__name__}: {e}"[:300]}
        if os.environ.get("BENCH_DEBUG"):
            traceback.print_exc()
    q.put(out)


def start(job):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=_worker, args=(job["source"], job["model"], q))
    p.start()
    job.update(proc=p, q=q, t0=time.time())
    return job


def poll(job):
    try:
        return job["q"].get_nowait()
    except Exception:
        pass
    if time.time() - job["t0"] > config.TIME_LIMIT_SEC:
        job["proc"].terminate()
        return {"status": "timeout", "error": f"> {config.TIME_LIMIT_SEC}s"}
    if not job["proc"].is_alive():
        try:
            return job["q"].get(timeout=2)
        except Exception:
            return {"status": "crashed", "error": f"exit code {job['proc'].exitcode}"}
    return None


def write_catalog():
    cat = {"models": [{"name": n, "family": f, "status": s["status"],
                       "same_as": s.get("same_as"), "reason": s.get("reason")} for n, f, s in MODELS],
           "config": {k: getattr(config, k) for k in
                      ["N_TRAIN_BENIGN", "N_VAL_BENIGN", "N_TEST_BENIGN", "N_TEST_ATTACK",
                       "THRESHOLD_PERCENTILE", "TIME_LIMIT_SEC", "SEED", "PCAP_URL"]},
           "windows": config.WINDOWS}
    s = config.FEATURES / "summary.json"
    if s.exists():
        cat["data"] = json.loads(s.read_text())
    (config.RESULTS_CSV.parent / "catalog.json").write_text(json.dumps(cat, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--sources", nargs="*", default=SOURCES)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--time-limit", type=int)
    args = ap.parse_args()
    if args.time_limit:
        config.TIME_LIMIT_SEC = args.time_limit

    runnable = [n for n, f, s in MODELS if s["status"] in ("run", "custom")]
    if args.list:
        from collections import Counter
        print(Counter(s["status"] for _, _, s in MODELS))
        for n, f, s in MODELS:
            extra = s.get("same_as") or s.get("reason") or ""
            print(f"  [{s['status']:9s}] {n:45s} {extra}")
        return
    if args.models:
        runnable = [n for n in runnable if n in args.models]

    config.RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    write_catalog()
    jobs = [{"source": s, "model": m} for m in runnable for s in args.sources]
    slow = ("Gaussian KDE", "Neural Autoregressive Flow (NAF)", "Neural Spline Flows",
            "Student-t Mixture Model", "Variational Autoencoder (VAE)", "RealNVP",
            "Masked Autoregressive Flow (MAF)", "Parsimonious Gaussian Mixture Model")
    jobs.sort(key=lambda j: (j["model"] not in slow, j["model"], j["source"]))
    jobs = jobs[args.shard::args.num_shards]
    new = not config.RESULTS_CSV.exists()
    fh = open(config.RESULTS_CSV, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
    if new:
        w.writeheader()
    running, done, t_start = [], 0, time.time()
    print(f"{len(jobs)} runs · {args.workers} workers · limit {config.TIME_LIMIT_SEC}s", flush=True)
    while jobs or running:
        while jobs and len(running) < args.workers:
            running.append(start(jobs.pop(0)))
        still = []
        for j in running:
            r = poll(j)
            if r is None:
                still.append(j); continue
            j["proc"].join(5)
            w.writerow({"source": j["source"], "model": j["model"],
                        "family": BY_NAME[j["model"]][1], **r}); fh.flush()
            done += 1
            f1 = r.get("F1")
            print(f"[{done}] {(time.time()-t_start)/60:5.1f} min  {j['source']:12s} {j['model']:42s} "
                  f"{r['status']:8s} {'F1=%.3f FPR=%.3f FNR=%.3f' % (f1, r['FPR'], r['FNR']) if f1 is not None else r.get('error','')}",
                  flush=True)
        running = still
        time.sleep(0.2)
    fh.close()


if __name__ == "__main__":
    mp.freeze_support()
    main()
