"""Priority scheduler for the grg1 v2 sweep (one long-lived process for all stages).

Every cell is the same run_method.py call run_sweep.py makes (run_sweep.cell_command), with the
same resume rule (a cell is done when its raw CSV has the expected row count) and the same raw
CSV naming (<method>__<dataset>__<subject>.csv). What it adds over run_sweep.py:
  * stages in priority order from a plan JSON (re-read when it changes); free slots backfill
    with lower-priority cells when the head of the queue is blocked by a per-method cap;
  * a control JSON re-read every loop: cpu/gpu slots, pause, per-method caps, thread cost,
    RAM / VRAM reservations, min free RAM / VRAM, extra env (change it without a restart);
  * a ledger TSV with one row per finished cell: wall, CPU user+sys and peak RSS of the
    largest process in the cell's tree (os.wait4 rusage), exit code, outer timeout flag;
  * a state file of running cells so a restarted scheduler adopts still-running orphans
    instead of launching duplicates.

Plan stage fields: name, manifest, methods (list | "all" | "in_domain_or_generalist"),
mode (canonical|battery), canonical_rows (1|2), so3, raw_dir, save_mask, subjects (optional
TSV with species,dataset,subject_id to restrict), enabled (default true).

Usage: python scheduler.py --plan plan.json --control ~/bex_results/sweep/control.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "harness"))
import registry_grg1 as R  # noqa: E402
import run_sweep  # noqa: E402

STATE_DIR = Path("~/bex_results/sweep").expanduser()
LEDGER_COLS = ["stage", "method", "species", "dataset", "subject_id", "domain", "gpu", "start",
               "end", "wall_s", "cpu_user_s", "cpu_sys_s", "maxrss_mb", "rc", "outer_timeout",
               "rows", "load1_at_start", "wrapper_sha12", "vram_mb"]
DEFAULT_CONTROL = {"cpu_slots": 8, "gpu_slots": 3, "pause": False, "min_free_ram_gb": 10,
                   "min_free_vram_gb": 4, "method_caps": {}, "cpu_cost": {}, "ram_gb": {},
                   "vram_gb": {}, "default_ram_gb": 3, "default_vram_gb": 4, "env": {},
                   "ram_ramp_s": {}, "poll_s": 5}


def log(msg: str) -> None:
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def mem_available_gb() -> float:
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1048576
    return 0.0


_vram = {"t": 0.0, "free": 0.0}


def vram_free_gb() -> float:
    if time.time() - _vram["t"] > 3:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total",
                                  "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=20).stdout.split(",")
            _vram["free"] = (float(out[1]) - float(out[0])) / 1024
        except Exception:
            _vram["free"] = 0.0
        _vram["t"] = time.time()
    return _vram["free"]


def load_json(path: Path, default: dict) -> dict:
    try:
        return {**default, **json.loads(path.read_text())}
    except FileNotFoundError:
        return dict(default)


def stage_rows(st: dict) -> list[dict]:
    rows = run_sweep.load_manifest(set(), 0, None, str(HERE / st["manifest"]))
    if st.get("subjects"):
        p = Path(st["subjects"])
        with open(p if p.is_absolute() else HERE / p) as fh:
            keep = {(r["species"], r["dataset"], r["subject_id"])
                    for r in csv.DictReader(fh, delimiter="\t")}
        rows = [r for r in rows if (r["species"], r["dataset"], r["subject_id"]) in keep]
    return rows


def stage_methods(st: dict, sp: str) -> list[str]:
    """Method selector of a stage for one species: 'all', 'in_domain_or_generalist',
    'out_of_domain' (applicable cells off the claimed species), or an explicit list."""
    sel = st["methods"]
    if sel == "all":
        return list(R.REGISTRY)
    if sel == "in_domain_or_generalist":
        return [m for m, e in R.REGISTRY.items()
                if sp in e.get("claimed", ()) or e["role"] == "generalist"]
    if sel == "out_of_domain":
        return [m for m, e in R.REGISTRY.items() if sp not in e.get("claimed", ())]
    return [R.ALIASES.get(m, m) for m in sel]


def stage_params(st: dict) -> dict:
    p = dict(mode=st.get("mode", "canonical"), so3=st.get("so3", 24),
             crow=st.get("canonical_rows", 2), axis_set=st.get("axis_set", "all"),
             std=st.get("standard", "native"), save_mask=st.get("save_mask"))
    p["need"] = run_sweep.expected_rows(p["mode"], p["so3"], p["crow"], p["axis_set"])
    return p


def stage_cells(st: dict, exclude: set = frozenset(), systematic: set = frozenset(),
                cpu_offload: bool = False) -> tuple[list, list]:
    """(cells, skipped) for one stage; cells are dicts, subject-major as run_sweep.
    exclude = methods offloaded to Slurm (never queued on grg1); systematic = (method, dataset)
    pairs stopped by the futility rule."""
    pp = stage_params(st)
    raw = Path(st["raw_dir"]).expanduser()
    raw.mkdir(parents=True, exist_ok=True)
    cells, skipped = [], []
    for s in stage_rows(st):
        for m in stage_methods(st, s["species"]):
            run, domain, reason = R.applicable(m, s["species"])
            if not run:
                skipped.append((m, s, reason))
                continue
            if m in exclude or (m, s["dataset"]) in systematic or (
                    cpu_offload and not R.REGISTRY[m]["gpu"]
                    and m not in st.get("grg1_pinned", [])):   # CPU methods -> Slurm here
                continue
            out = raw / f"{m}__{s['dataset']}__{s['subject_id']}.csv"
            if run_sweep.cell_done(out, pp["need"]):
                continue
            cells.append(dict(stage=st["name"], m=m, s=s, out=out, domain=domain, **pp))
    if skipped:
        with (raw / f"_skipped_by_design__{st['name']}.tsv").open("w") as fh:
            fh.write("method\tspecies\tdataset\tsubject_id\tstatus\treason\n")
            for m, s, reason in skipped:
                fh.write(f"{m}\t{s['species']}\t{s['dataset']}\t{s['subject_id']}\t"
                         f"skipped_by_design\t{reason}\n")
    return cells, skipped


def load_slow(plan: dict) -> set:
    """Methods offloaded to Quartz Slurm: plan['slow_methods_file'] (one method per line, # comments)."""
    f = plan.get("slow_methods_file")
    if not f:
        return set()
    return {ln.split("#")[0].strip() for ln in (HERE / f).read_text().splitlines()} - {""}


def gpu_offload(plan: dict, st: dict) -> set:
    """GPU methods released to Slurm GPU workers in this stage: plan['slurm_gpu_methods'] (method -> GPU models
    that passed the grg1 equivalence test, benchmark/slurm/equivalence/GPU_EQUIVALENCE.md) for the stages in
    plan['slurm_gpu_stages'], except stages listed for the method in plan['slurm_gpu_keep_grg1'] (kept on grg1).
    Their cells are never queued on grg1 (export_slurm_cells.py exports them)."""
    if st["name"] not in plan.get("slurm_gpu_stages", []):
        return set()
    keep = plan.get("slurm_gpu_keep_grg1", {})
    return {m for m, models in plan.get("slurm_gpu_methods", {}).items()
            if models and st["name"] not in keep.get(m, [])}


def key(c: dict) -> str:
    return str(c["out"])


_sha: dict[str, tuple[float, str]] = {}


def wrapper_sha12(m: str) -> str:
    """First 12 hex of the wrapper's SHA-256 at launch (cached by mtime): ties every ledger row
    to the wrapper version that produced it, so cells run before a wrapper fix can be found."""
    import hashlib
    p = run_sweep.METHODS_DIR / f"run_{m}.sh"
    mt = p.stat().st_mtime
    if m not in _sha or _sha[m][0] != mt:
        _sha[m] = (mt, hashlib.sha256(p.read_bytes()).hexdigest()[:12])
    return _sha[m][1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default=str(HERE / "plan.json"))
    ap.add_argument("--control", default=str(STATE_DIR / "control.json"))
    ap.add_argument("--ledger", default=str(STATE_DIR / "ledger.tsv"))
    a = ap.parse_args()
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    (STATE_DIR / "logs").mkdir(exist_ok=True)
    plan_p, ctl_p, ledger_p = Path(a.plan), Path(a.control).expanduser(), Path(a.ledger)
    state_p = STATE_DIR / "running.json"
    if not ledger_p.exists():
        ledger_p.write_text("\t".join(LEDGER_COLS) + "\n")

    running: dict[str, dict] = {}   # key -> cell + proc info
    # single instance: a second scheduler would launch duplicate cells and clobber running.json
    import fcntl
    lock_fh = open(STATE_DIR / "scheduler.lock", "w")
    try:
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("another scheduler holds ~/bex_results/sweep/scheduler.lock")
    (STATE_DIR / "scheduler.pid").write_text(str(os.getpid()))
    # adopt orphans of a previous scheduler instance
    if state_p.exists():
        for k, info in json.loads(state_p.read_text()).items():
            try:
                os.kill(info["pid"], 0)
                running[k] = dict(info, adopted=True)
                log(f"adopted running pid {info['pid']} {k}")
            except (ProcessLookupError, PermissionError):
                pass
    attempted: set[str] = set()     # cells launched this session (never relaunched)
    pending: list[dict] = []
    # futility rule (PROTOCOL §5 deviation 2026-12-10): 3 consecutive timeouts of one method on one
    # dataset -> its remaining cells are failed_timeout_systematic and never run
    fut_p = STATE_DIR / "futility.json"
    fut = json.loads(fut_p.read_text()) if fut_p.exists() else {"consecutive": {}, "systematic": []}
    systematic = {tuple(x) for x in fut["systematic"]}
    newly_systematic: list[tuple] = []
    plan_mtime = -1.0
    ctl = DEFAULT_CONTROL
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    def save_state() -> None:
        state_p.write_text(json.dumps({k: {x: (str(v) if isinstance(v, Path) else v)
                                           for x, v in c.items()
                                           if x in ("pid", "stage", "m", "out", "gpu", "start",
                                                    "deadline", "cpu", "ram", "vram", "s",
                                                    "domain", "load1", "wsha", "vram_peak")}
                                       for k, c in running.items()}))

    def ledger_write(rec: dict) -> None:
        with ledger_p.open("a") as fh:
            fh.write("\t".join(str(rec.get(x, "")) for x in LEDGER_COLS) + "\n")

    def finish(k: str, status: int, ru, timed_out: bool) -> None:
        c = running.pop(k)
        rows = 0
        out = Path(c["out"])
        all_timeout = timed_out
        if out.exists():
            with out.open() as fh:
                rr = list(csv.DictReader(fh))
            rows = len(rr)
            all_timeout = timed_out or (rows > 0 and all(
                (r.get("error") or "").lower().startswith("timeout") for r in rr))
        s = c.get("s", {})
        rec = {"stage": c["stage"], "method": c["m"], "species": s.get("species", ""),
               "dataset": s.get("dataset", ""), "subject_id": s.get("subject_id", ""),
               "domain": c.get("domain", ""), "gpu": int(bool(c.get("gpu"))),
               "start": time.strftime("%F %T", time.localtime(c["start"])),
               "end": time.strftime("%F %T"), "wall_s": f"{time.time() - c['start']:.1f}",
               "cpu_user_s": f"{ru.ru_utime:.1f}" if ru else "",
               "cpu_sys_s": f"{ru.ru_stime:.1f}" if ru else "",
               "maxrss_mb": f"{ru.ru_maxrss / 1024:.0f}" if ru else "",
               "rc": "" if status is None else (os.waitstatus_to_exitcode(status) if ru else status),
               "outer_timeout": int(timed_out), "rows": rows,
               "load1_at_start": c.get("load1", ""), "wrapper_sha12": c.get("wsha", ""),
               "vram_mb": c.get("vram_peak", "")}
        ledger_write(rec)
        killed = rec["rc"] == -9 and not timed_out and rows == 0   # operator kill: no outcome
        if s.get("dataset") and not killed:
            fk = f"{c['m']}|{s['dataset']}"
            n = fut["consecutive"].get(fk, 0) + 1 if all_timeout else 0
            fut["consecutive"][fk] = n
            if n >= 3 and (c["m"], s["dataset"]) not in systematic:
                systematic.add((c["m"], s["dataset"]))
                fut["systematic"].append([c["m"], s["dataset"]])
                newly_systematic.append((c["m"], s["dataset"]))
                log(f"futility: {c['m']} x {s['dataset']} -> failed_timeout_systematic")
            fut_p.write_text(json.dumps(fut))

    def sample_vram() -> None:
        """Peak GPU memory per running cell (compute apps mapped to the cell's session id)."""
        try:
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                  "--format=csv,noheader,nounits"], capture_output=True,
                                 text=True, timeout=20).stdout
        except Exception:
            return
        by_sid: dict[int, float] = {}
        for line in out.splitlines():
            try:
                pid, mem = (int(float(x)) for x in line.split(","))
                sid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[3])
            except (ValueError, OSError, IndexError):
                continue
            by_sid[sid] = by_sid.get(sid, 0) + mem
        for c in running.values():
            if c.get("pid") in by_sid:
                c["vram_peak"] = max(c.get("vram_peak", 0), by_sid[c["pid"]])

    log(f"scheduler start pid={os.getpid()} plan={plan_p}")
    while True:
        ctl = load_json(ctl_p, DEFAULT_CONTROL)
        # (re)load plan
        if plan_p.stat().st_mtime != plan_mtime:
            plan_mtime = plan_p.stat().st_mtime
            plan = json.loads(plan_p.read_text())
            pending = []
            queued: set[str] = set()   # a cell listed by several stages runs once (first stage)
            for st in plan["stages"]:
                if not st.get("enabled", True):
                    continue
                cells, skipped = stage_cells(st, load_slow(plan) | gpu_offload(plan, st), systematic,
                                             st["name"] in plan.get("slurm_cpu_stages", []))
                cells = [c for c in cells if key(c) not in running and key(c) not in attempted
                         and key(c) not in queued]
                queued.update(key(c) for c in cells)
                pending += cells
                log(f"stage {st['name']}: pending={len(cells)} skipped_by_design={len(skipped)}")
        # futility: drop the remaining cells of newly systematic (method, dataset) pairs
        if newly_systematic:
            ns = set(newly_systematic)
            keep = []
            for c in pending:
                if (c["m"], c["s"]["dataset"]) in ns:
                    ledger_write({"stage": c["stage"], "method": c["m"], "species": c["s"]["species"],
                                  "dataset": c["s"]["dataset"], "subject_id": c["s"]["subject_id"],
                                  "domain": c["domain"], "end": time.strftime("%F %T"),
                                  "rc": "timeout_systematic", "outer_timeout": 0, "rows": 0})
                else:
                    keep.append(c)
            pending = keep
            newly_systematic.clear()
        sample_vram()
        # reap
        for k, c in list(running.items()):
            if c.get("adopted"):
                try:
                    os.kill(c["pid"], 0)
                except ProcessLookupError:
                    finish(k, None, None, False)
                continue
            pid, status, ru = os.wait4(c["pid"], os.WNOHANG)
            if pid:
                finish(k, status, ru, False)
            elif time.time() > c["deadline"]:
                try:
                    os.killpg(c["pid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass
                _, status, ru = os.wait4(c["pid"], 0)
                finish(k, status, ru, True)
        # launch
        if not ctl["pause"] and not stop["flag"]:
            cpu_used = sum(c["cpu"] for c in running.values())
            gpu_used = sum(1 for c in running.values() if c["gpu"])
            per_m: dict[str, int] = {}
            per_st: dict[str, int] = {}
            for c in running.values():
                per_m[c["m"]] = per_m.get(c["m"], 0) + 1
                per_st[c["stage"]] = per_st.get(c["stage"], 0) + 1
            # declared RAM/VRAM is reserved only while a cell may still be ramping up
            # (ram_ramp_s per method, default 180 s); afterwards MemAvailable / nvidia-smi
            # already reflect its real usage
            now = time.time()
            ramp = ctl.get("ram_ramp_s", {})
            ram_res = sum(c["ram"] for c in running.values()
                          if now - c["start"] < ramp.get(c["m"], 180))
            vram_res = sum(c["vram"] for c in running.values()   # GPU tools allocate within ~45 s
                           if c["gpu"] and now - c["start"] < 45)
            launched = []
            mem_avail = mem_available_gb()
            for i, c in enumerate(pending):
                m = c["m"]
                gpu = R.REGISTRY[m]["gpu"]
                cap = ctl["method_caps"].get(m)
                if cap is not None and per_m.get(m, 0) >= cap:
                    continue
                scap = ctl.get("stage_caps", {}).get(c["stage"])
                if scap is not None and per_st.get(c["stage"], 0) >= scap:
                    continue
                cpu = 0 if gpu else ctl["cpu_cost"].get(m, 1)
                ram = ctl["ram_gb"].get(m, ctl["default_ram_gb"])
                vram = ctl["vram_gb"].get(m, ctl["default_vram_gb"]) if gpu else 0
                if gpu and gpu_used >= ctl["gpu_slots"]:
                    continue
                if not gpu and cpu_used + cpu > ctl["cpu_slots"]:
                    continue
                if mem_avail - ram_res < ram + ctl["min_free_ram_gb"]:
                    continue
                if gpu and vram_free_gb() - vram_res < vram + ctl["min_free_vram_gb"]:
                    continue
                reg = R.REGISTRY[m]
                cmd, outer = run_sweep.cell_command(m, c["s"], c["out"], reg, c["mode"], c["so3"],
                                                    c["save_mask"], c["crow"], c["std"],
                                                    c.get("axis_set", "all"))
                env = dict(os.environ, **{k: str(v) for k, v in ctl["env"].items()})
                lp = STATE_DIR / "logs" / c["stage"] / f"{Path(c['out']).stem}.log"
                lp.parent.mkdir(parents=True, exist_ok=True)
                with lp.open("w") as fh:
                    proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env,
                                            start_new_session=True)
                c.update(pid=proc.pid, gpu=gpu, start=time.time(), deadline=time.time() + outer,
                         cpu=cpu, ram=ram, vram=vram, load1=f"{os.getloadavg()[0]:.1f}",
                         wsha=wrapper_sha12(m))
                proc.returncode = 0  # reaped via os.wait4 above; stop Popen from waiting
                running[key(c)] = c
                attempted.add(key(c))
                launched.append(i)
                cpu_used += cpu
                gpu_used += int(gpu)
                per_m[m] = per_m.get(m, 0) + 1
                per_st[c["stage"]] = per_st.get(c["stage"], 0) + 1
                ram_res += ram
                vram_res += vram
                if gpu:
                    _vram["t"] = 0.0
                if len(launched) >= 4:   # ramp gently; next loop launches more
                    break
            for i in reversed(launched):
                pending.pop(i)
        save_state()
        if stop["flag"] and not running:
            log("stopped (SIGTERM, no running cells)")
            return
        if not pending and not running:
            log("all stages complete; idling until plan.json changes")
            while plan_p.stat().st_mtime == plan_mtime and not stop["flag"]:
                time.sleep(30)
            if stop["flag"]:
                return
            continue
        time.sleep(ctl["poll_s"])


if __name__ == "__main__":
    main()
