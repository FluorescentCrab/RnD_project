#!/usr/bin/env python3
"""
run_task_ollama.py -- same flow as run_task.py, but for the qwen (Ollama) workload only.

For every (intensity x device) combination and every game, repeat N times:

    check Ollama affinity  ->  cool down to ~50C (GPU and CPU)  ->  start qwen client (taskset)
    ->  wait until loaded  ->  re-check affinity + verify Ollama's device (GPU/CPU)
    ->  qwen runs alone for --ai-solo-wait s  ->  start per-core CPU logger  ->  run the game
    ->  stop CPU logger  ->  stop qwen  ->  collect everything

YOU start the Ollama server pinned to the right cores (the script only checks, never changes it):
    xonotic:             taskset -c 4-15 ollama serve
    every other game:    taskset -c 2-15 ollama serve
    CPU-only runs:       CUDA_VISIBLE_DEVICES="" taskset -c 2-15 ollama serve   (and --devices cpu)
Run one game (or the games that share a core set) per batch, restarting the server in between:
    python run_task_ollama.py --games xonotic
    python run_task_ollama.py --games glmark2 luanti supertuxkart

Checks (each run fails with a clear message instead of producing wrong data):
  * Ollama server/runner processes' allowed CPUs must equal the game's AI cores   (--no-check-affinity)
  * Ollama must really run qwen on the requested device, read from /api/ps        (--no-verify-device)

Reuses helpers from run_task.py: keep run_task.py, run_game.py, cpu_log.py and run_ai_workload.py
in the same folder.

    python run_task_ollama.py --games xonotic                  # 5 runs, 240 s, all intensities, gpu
    python run_task_ollama.py --games glmark2 --intensities high mid --runs 3
    python run_task_ollama.py --dry-run

Results:
    result_task_ollama/qwen_<intensity>_<device>/<game>/run_<k>/
        <mangohud>.csv (+ _summary.csv), nvidia_smi_<timestamp>.csv,
        ai_workload.log, ai_requests.csv, cpu_percore.csv, meta.json
    result_task_ollama/state.json   (progress; re-run the same command to resume)
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime

from run_game import GAMES_CONFIG
from cpu_partition import count_cpus
from run_task import (
    ALL_DEVICES, ALL_INTENSITIES, CPU_LOG_SCRIPT, RunError, add_partition_args,
    collect_csvs, combo_name, cores_for, fmt_hms, game_exe, get_cpu_temp, get_gpu_temp, load_state,
    parse_ai_summary, partition_problems, record_affinity, run_game, run_key, save_json,
    snapshot_raw, solo_wait, start_ai, start_cpu_log, stop_ai, stop_cpu_log, wait_for_temps,
    wait_until_ready,
)

MODEL = "qwen"
OLLAMA_MODEL = "qwen:0.5b"          # must match run_ai_workload.py
OLLAMA_URL = "http://localhost:11434"
OLLAMA_PROC_NAMES = ("ollama", "ollama_llama_server")  # server + runner process names


# ---------------------------------------------------------------- Ollama: device

def ollama_get(path, timeout=5):
    with urllib.request.urlopen(f"{OLLAMA_URL}{path}", timeout=timeout) as r:
        return json.load(r)


def ollama_device_status():
    """Return ('gpu'|'cpu'|'split'|None, details) for the loaded qwen model, from /api/ps."""
    try:
        models = ollama_get("/api/ps").get("models", [])
    except Exception:
        return None, "could not query /api/ps"
    for m in models:
        if str(m.get("name", "")).startswith("qwen"):
            size, vram = m.get("size", 0), m.get("size_vram", 0)
            if vram <= 0:
                return "cpu", f"size={size} size_vram=0"
            if vram >= size:
                return "gpu", f"size={size} size_vram={vram}"
            return "split", f"size={size} size_vram={vram} (partly on GPU)"
    return None, "qwen is not listed as loaded in /api/ps"


def verify_device(device):
    status, info = ollama_device_status()
    if status is None:
        raise RunError(f"cannot verify Ollama device: {info}")
    if status != device:
        hint = ('restart Ollama with CUDA_VISIBLE_DEVICES="" ' if device == "cpu"
                else "restart Ollama normally (GPU not used / not enough VRAM)")
        raise RunError(f"Ollama runs qwen on '{status}' but '{device}' was requested ({info}); {hint}")
    print(f"[+] Ollama is running qwen on {status.upper()} ({info}).")
    return status


# ---------------------------------------------------------------- Ollama: CPU affinity (read-only)

def parse_cpulist(s):
    """'2-15' -> {2..15}; '0,2-4' -> {0,2,3,4}."""
    cpus = set()
    for part in s.strip().split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def ollama_pids():
    pids = set()
    for name in OLLAMA_PROC_NAMES:
        r = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True)
        pids.update(int(p) for p in r.stdout.split())
    return sorted(pids)


def read_affinity(pid):
    """Allowed-CPU list of a process, e.g. '4-15' (None if unreadable)."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("Cpus_allowed_list:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def check_affinity(expected_cores):
    """Every Ollama process must be allowed on exactly `expected_cores`. Raises RunError otherwise."""
    pids = ollama_pids()
    if not pids:
        raise RunError("no Ollama process found (is `ollama serve` running?)")
    expected = parse_cpulist(expected_cores)
    actual, bad = {}, []
    for pid in pids:
        a = read_affinity(pid)
        actual[pid] = a
        if a is None or parse_cpulist(a) != expected:
            bad.append(pid)
    if bad:
        detail = ", ".join(f"pid {p}: {actual[p] or 'unreadable'}" for p in bad)
        raise RunError(f"Ollama CPU affinity != expected cores {expected_cores} ({detail}). "
                       f"Restart it with: taskset -c {expected_cores} ollama serve")
    print(f"[+] Ollama affinity OK: all {len(pids)} process(es) restricted to cores {expected_cores}.")
    return {"expected": expected_cores, "pids": actual}


def ai_cores_for(game, args):
    return cores_for(game, args)[1]


# ---------------------------------------------------------------- planning

def preflight(args):
    problems = []
    for f in ("run_game.py", "run_task.py"):
        if not os.path.isfile(f):
            problems.append(f"{f} not found in {os.getcwd()} (run from the folder with the scripts)")
    if not os.path.isfile(CPU_LOG_SCRIPT):
        problems.append(f"cpu_log.py not found ({CPU_LOG_SCRIPT})")
    if not os.path.exists("/proc/stat"):
        problems.append("/proc/stat not found (per-core CPU logging needs Linux)")
    if not os.path.isfile(os.path.expanduser(args.ai_script)):
        problems.append(f"AI script not found: {args.ai_script} (use --ai-script /path/to/run_ai_workload.py)")

    for tool in ("nvidia-smi", "mangohud", "taskset", "pgrep"):
        if shutil.which(tool) is None:
            problems.append(f"'{tool}' not found in PATH")
    if shutil.which("nvidia-smi") and get_gpu_temp() is None:
        problems.append("nvidia-smi is installed but the GPU temperature could not be read")
    if not args.no_cpu_wait and get_cpu_temp() is None:
        problems.append("no CPU temperature sensor found (k10temp/coretemp in /sys/class/hwmon); "
                        "fix it or use --no-cpu-wait")

    for g in args.games:
        exe = game_exe(GAMES_CONFIG[g])
        found = (os.path.isfile(exe) and os.access(exe, os.X_OK)) if os.sep in exe else shutil.which(exe)
        if not found:
            problems.append(f"game '{g}': executable not found: {exe}")

    # Step 3 pinning rules: disjoint masks, no shared physical core, CPUs exist.
    problems += partition_problems(args.games, args)

    try:
        names = [m.get("name", "") for m in ollama_get("/api/tags").get("models", [])]
        if OLLAMA_MODEL not in names:
            problems.append(f"Ollama is running but '{OLLAMA_MODEL}' is not pulled (run: ollama pull {OLLAMA_MODEL})")
    except Exception as e:
        problems.append(f"Ollama server not reachable at {OLLAMA_URL} ({e}); start it with `ollama serve`")

    # Fail fast if the server's pinning doesn't match the first game's cores.
    if not args.no_check_affinity and args.games:
        try:
            check_affinity(ai_cores_for(args.games[0], args))
        except RunError as e:
            problems.append(f"[{args.games[0]}] {e}")
    if len({ai_cores_for(g, args) for g in args.games}) > 1:
        problems.append(f"the selected games need different AI cores ({', '.join(args.games)}); "
                        f"run them in separate batches with the Ollama server restarted in between")

    try:
        r = subprocess.run([args.ai_python, "-c", "import torch, requests, datasets, torchvision, transformers"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            last = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "see --ai-python"
            problems.append(f"{args.ai_python} cannot import the modules run_ai_workload.py needs ({last})")
    except OSError as e:
        problems.append(f"cannot run --ai-python {args.ai_python}: {e}")
    return problems


# ---------------------------------------------------------------- one run

def run_one(combo, game, k, args):
    _, intensity, device = combo
    name = combo_name(combo)
    cores = ai_cores_for(game, args)
    rdir = os.path.join(args.results_dir, name, game, f"run_{k}")
    if os.path.exists(rdir):  # leftover from an interrupted/failed attempt: keep it, don't mix
        os.rename(rdir, f"{rdir}_prev_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(rdir)
    log_path = os.path.join(rdir, "ai_workload.log")
    req_csv = os.path.join(rdir, "ai_requests.csv")
    cpu_csv = os.path.join(rdir, "cpu_percore.csv")
    meta_path = os.path.join(rdir, "meta.json")
    meta = {"combo": name, "model": MODEL, "ollama_model": OLLAMA_MODEL, "intensity": intensity,
            "device": device, "game": game, "run": k, "duration_s": args.duration,
            "ai_cores": cores, "game_cores": cores_for(game, args)[0], "ai_threads": count_cpus(cores),
            "telemetry_cpu": args.telemetry_cpu, "status": "incomplete",
            "started": datetime.now().isoformat(timespec="seconds")}
    save_json(meta_path, meta)

    try:
        # 0) fail fast, before spending time on a cooldown
        if not args.no_check_affinity:
            meta["ollama_affinity_pre"] = check_affinity(cores)

        # 1) cool down (nothing of ours is running now, so this is a true cooldown)
        reached, g, c = wait_for_temps(args.gpu_target, None if args.no_cpu_wait else args.cpu_target,
                                       args.poll_interval, args.cooldown_timeout)
        meta.update(started_hot=not reached, start_gpu_temp=g,
                    start_cpu_temp=round(c, 1) if c is not None else None,
                    gpu_target=args.gpu_target, cpu_target=None if args.no_cpu_wait else args.cpu_target)
        save_json(meta_path, meta)
    except RunError as e:
        meta.update(status="failed", error=str(e))
        save_json(meta_path, meta)
        raise

    before = snapshot_raw(game)
    proc, log, _ = start_ai(combo, game, log_path, req_csv, args)
    cpu_proc = None
    n_mango = 0
    try:
        wait_until_ready(proc, MODEL, log_path, args.ready_timeout)
        record_affinity(proc.pid, os.path.join(rdir, "ai_affinity.txt"))  # the qwen CLIENT process

        # Re-check now that the runner process exists (it is spawned when the model loads).
        if not args.no_check_affinity:
            meta["ollama_affinity"] = check_affinity(cores)
        if not args.no_verify_device:
            if intensity == "idle":
                print("[*] Idle intensity: no requests are sent, skipping device verification.")
            else:
                time.sleep(1)  # let the first request(s) register in /api/ps
                meta["ollama_device_actual"] = verify_device(device)

        solo_wait(proc, args.ai_solo_wait)
        cpu_proc = start_cpu_log(cpu_csv, args)  # sampling starts right before the game ...
        meta.update(per_core_csv="cpu_percore.csv", cpu_interval_ms=args.cpu_interval,
                    game_started_epoch=round(time.time(), 3))
        save_json(meta_path, meta)
        run_game(game, args, proc)
        meta["game_finished_epoch"] = round(time.time(), 3)
        meta["status"] = "ok"
    except RunError as e:
        meta.update(status="failed", error=str(e))
        raise
    except BaseException:
        meta["status"] = "interrupted"
        raise
    finally:
        stop_cpu_log(cpu_proc)  # ... and ends right after it (also on failure / Ctrl+C)
        n_mango = collect_csvs(before, game, rdir)  # partial data is kept even on failure
        stop_ai(proc, log)
        meta["mangohud_csvs"] = n_mango
        meta["ai_requests"] = parse_ai_summary(log_path)
        meta["finished"] = datetime.now().isoformat(timespec="seconds")
        save_json(meta_path, meta)

    if n_mango == 0:
        meta.update(status="failed", error="no MangoHud CSV was produced")
        save_json(meta_path, meta)
        raise RunError("no MangoHud CSV was produced")
    return meta


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description="Per-run qwen (Ollama) workload + game benchmark with GPU/CPU cooldown.")
    p.add_argument("--runs", type=int, default=5, help="Runs per game per combination (default: 5)")
    p.add_argument("--duration", type=int, default=240, help="Seconds per game run (default: 240)")
    p.add_argument("--intensities", nargs="+", choices=ALL_INTENSITIES, default=ALL_INTENSITIES)
    p.add_argument("--devices", nargs="+", choices=ALL_DEVICES, default=["gpu"],
                   help="Device Ollama must be running on (default: gpu). Set by how YOU started the server.")
    p.add_argument("--games", nargs="+", choices=list(GAMES_CONFIG), default=list(GAMES_CONFIG),
                   help="Games to run (default: all). Games needing different AI cores must be separate batches.")
    add_partition_args(p)
    p.add_argument("--no-check-affinity", action="store_true", help="Don't check the Ollama server's CPU affinity")
    p.add_argument("--no-verify-device", action="store_true", help="Don't check /api/ps that qwen is on the requested device")
    p.add_argument("--gpu-target", type=float, default=50, help="GPU temp to reach before each run (default: 50)")
    p.add_argument("--cpu-target", type=float, default=50, help="CPU temp to reach before each run (default: 50)")
    p.add_argument("--no-cpu-wait", action="store_true", help="Cool down on GPU temperature only")
    p.add_argument("--cooldown-timeout", type=int, default=600,
                   help="Max seconds to wait for the cooldown; then the run starts 'hot' (default: 600)")
    p.add_argument("--poll-interval", type=int, default=5)
    p.add_argument("--ai-solo-wait", type=int, default=120,
                   help="Seconds qwen runs alone after loading, before the game starts (default: 120)")
    p.add_argument("--ready-timeout", type=int, default=300,
                   help="Max seconds for the workload to finish loading (default: 300)")
    p.add_argument("--ai-script", default="run_ai_workload.py", help="Path to run_ai_workload.py")
    p.add_argument("--ai-python", default=sys.executable,
                   help="Python used to run the AI script, e.g. a venv with torch (default: this Python)")
    p.add_argument("--results-dir", default="result_task_ollama", help="Where everything is saved (default: ./result_task_ollama)")
    p.add_argument("--cpu-interval", type=float, default=30, help="Per-core CPU sampling interval in ms (default: 30)")
    p.add_argument("--fresh", action="store_true", help="Ignore saved progress and redo every run")
    p.add_argument("--dry-run", action="store_true", help="Only print the plan")
    p.add_argument("--skip-preflight", action="store_true", help="Skip the startup sanity checks")
    args = p.parse_args()

    args.results_dir = os.path.abspath(args.results_dir)
    combos = [(MODEL, i, d) for i in args.intensities for d in args.devices]
    all_runs = [(c, g, k) for c in combos for g in args.games for k in range(1, args.runs + 1)]
    os.makedirs(args.results_dir, exist_ok=True)
    state_path = os.path.join(args.results_dir, "state.json")
    state = {"completed": [], "failed": {}, "hot": []} if args.fresh else load_state(state_path)
    pending = [r for r in all_runs if run_key(*r) not in state["completed"]]

    per_run = args.ai_solo_wait + args.duration + 20
    print("=" * 60)
    print(f"[*] qwen ({OLLAMA_MODEL}) via Ollama")
    print(f"[*] {len(combos)} combinations x {len(args.games)} games x {args.runs} runs = {len(all_runs)} runs "
          f"({len(all_runs) - len(pending)} already done, {len(pending)} to run)")
    print(f"[*] Games: {', '.join(args.games)}")
    for g in args.games:
        gc, ac = cores_for(g, args)
        print(f"[*] {g}: game CPUs {gc}, Ollama/AI CPUs {ac} "
              f"(client num_thread={count_cpus(ac)}, affinity check: {'off' if args.no_check_affinity else 'on'})")
    if args.telemetry_cpu is not None:
        print(f"[*] cpu_log.py and nvidia-smi sidecar pinned to CPU {args.telemetry_cpu}")
    print(f"[*] Cooldown before every run: GPU ≤ {args.gpu_target:g}°C"
          + ("" if args.no_cpu_wait else f" and CPU ≤ {args.cpu_target:g}°C")
          + f" (timeout {args.cooldown_timeout}s)")
    print(f"[*] Estimated: >= {fmt_hms(per_run * len(pending))} (cooldowns and model loading not included)")
    print(f"[*] Results: {args.results_dir}")
    if "cpu" in args.devices:
        print('[!] CPU runs: Ollama must have been started with CUDA_VISIBLE_DEVICES="" (runs fail otherwise).')
    print("=" * 60)
    if args.dry_run or not pending:
        return

    if not args.skip_preflight:
        problems = preflight(args)
        if problems:
            print("[!] Preflight checks failed:")
            for pr in problems:
                print(f"    - {pr}")
            sys.exit(1)
        print("[+] Preflight checks passed.")

    try:
        for i, (combo, game, k) in enumerate(pending):
            key = run_key(combo, game, k)
            print(f"\n{'#' * 60}\n[#] Run {i + 1}/{len(pending)}: {key}\n{'#' * 60}")
            try:
                meta = run_one(combo, game, k, args)
                state["completed"].append(key)
                state["failed"].pop(key, None)
                if meta.get("started_hot"):
                    if key not in state["hot"]:
                        state["hot"].append(key)
                elif key in state["hot"]:
                    state["hot"].remove(key)
                req = meta.get("ai_requests", {})
                print(f"[+] {key} done. AI requests: {req.get('fulfilled', '?')} fulfilled, {req.get('failed', '?')} failed.")
            except RunError as e:
                state["failed"][key] = str(e)
                print(f"[!] {key} FAILED: {e}. Moving on.")
            save_json(state_path, state)
    except KeyboardInterrupt:
        save_json(state_path, state)
        print("\n[!] Interrupted by user. Re-run the same command to resume.")
        sys.exit(130)

    print("\n" + "=" * 60)
    print(f"[+] Done. Completed: {len(state['completed'])}/{len(all_runs)}")
    if state["hot"]:
        print(f"[!] {len(state['hot'])} run(s) started above the cooldown target ('started hot'):")
        for key in state["hot"]:
            print(f"    - {key}")
    if state["failed"]:
        print("[!] Failed runs (re-run the same command to retry them):")
        for key, why in state["failed"].items():
            print(f"    - {key}: {why}")


if __name__ == "__main__":
    main()
