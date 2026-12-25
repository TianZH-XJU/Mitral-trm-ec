"""G4 resource monitor v2: watch the e10 cross-architecture full runs.

v2 changes (after the first false alert):
  * worker discovery matches ARGUMENT ELEMENTS (a cmdline element equal to
    "e10_crossarch_official.py" plus the element pair --arch <name>), so
    probes and wrappers whose command strings merely CONTAIN the filename
    are not mistaken for workers;
  * the stall rule uses CPU-TIME growth, not output-file mtime: the tfm
    worker legitimately writes no file for ~2 h while a gen seed runs, so
    the v1 mtime rule false-alarmed; a worker is only stalled when its
    cpu_times total has not advanced by >= 1 s over 30 minutes;
  * RSS cap per worker stays at 500 MiB.

Any hard alert exits with code 42 immediately (the runtime notification
wakes the session); all workers exited -> summary + exit 0; no workers
seen within 120 s -> exit 1; --max-minutes reached -> exit 3.
"""

import argparse
import json
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
SUPP = ROOT / "runs" / "gate_exp" / "supp"
ARCHS = ("gru", "rnn", "lstm", "tfm")
RSS_CAP_MIB = 500.0
STALL_SECONDS = 30 * 60
STALL_MIN_CPU_S = 1.0
SAMPLE_SECONDS = 30


def log_line(line):
    print(line, flush=True)
    with open(SUPP / "review_g4_monitor.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def classify_workers(me):
    """Live e10 workers keyed by arch, with a cpu-time snapshot each."""
    found = {}
    for p in psutil.process_iter(["pid", "cmdline", "cpu_times"]):
        try:
            if p.info["pid"] == me:
                continue
            args = p.info["cmdline"] or []
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if not any(a.endswith("e10_crossarch_official.py") for a in args):
            continue
        if any(a.endswith("e10_g4_monitor.py") for a in args):
            continue  # the other sampler instance
        if "--arch" not in args:
            continue
        try:
            arch = args[args.index("--arch") + 1]
        except IndexError:
            continue
        if arch in ARCHS:
            ct = p.info["cpu_times"]
            found[arch] = {"proc": p,
                           "cpu": (ct.user + ct.system) if ct else 0.0,
                           "since": time.time()}
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-minutes", type=int, default=960)
    args = ap.parse_args()

    me = psutil.Process().pid
    t0 = time.time()
    peaks = {a: 0.0 for a in ARCHS}
    seen = set()
    cpu_snap = {}  # pid -> (cpu_total, wall_when_sampled)
    log_line(f"[monitor] v2 armed at {time.strftime('%FT%T')} "
             f"watching {', '.join(ARCHS)}")

    while True:
        workers = classify_workers(me)
        for a, w in workers.items():
            seen.add(a)
            p = w["proc"]
            try:
                rss = p.memory_info().rss / 1048576
                ct = p.cpu_times()
                cpu = ct.user + ct.system
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
            peaks[a] = max(peaks[a], rss)
            if rss > RSS_CAP_MIB:
                log_line(f"[monitor] HARD ALERT rss_cap arch={a} "
                         f"pid={p.pid} rss={rss:.1f} MiB")
                raise SystemExit(42)
            prev = cpu_snap.get(p.pid)
            if prev is not None:
                d_cpu = cpu - prev[0]
                d_wall = time.time() - prev[1]
                if d_wall >= STALL_SECONDS and d_cpu < STALL_MIN_CPU_S:
                    log_line(f"[monitor] HARD ALERT stall arch={a} "
                             f"pid={p.pid} cpu+{d_cpu:.2f}s over "
                             f"{d_wall/60:.0f} min")
                    raise SystemExit(42)
            cpu_snap[p.pid] = (cpu, time.time())
        if not workers and seen:
            mins = (time.time() - t0) / 60
            summary = {a: {"peak_rss_mib": round(peaks[a], 1)}
                       for a in sorted(seen)}
            log_line(f"[monitor] all workers exited after {mins:.1f} min "
                     f"summary={json.dumps(summary)}")
            raise SystemExit(0)
        if not workers and not seen and time.time() - t0 > 120:
            log_line("[monitor] no workers found within 120 s")
            raise SystemExit(1)
        if time.time() - t0 > args.max_minutes * 60:
            log_line(f"[monitor] max runtime reached ({args.max_minutes} min)")
            raise SystemExit(3)
        time.sleep(SAMPLE_SECONDS)


if __name__ == "__main__":
    main()
