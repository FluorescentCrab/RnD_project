#!/usr/bin/env python3
"""
run_task.py -- for every (AI model x intensity x device) combination and every game, repeat N times:

    cool down to ~50C (GPU and CPU)  ->  start AI workload (taskset)  ->  wait until loaded
    ->  AI runs alone for --ai-solo-wait s  ->  start per-core CPU logger  ->  run the game
    ->  stop CPU logger  ->  stop AI workload  ->  collect everything into result_task/

CPU partition (defaults; override with --game-cores / --ai-cores / the per-game flags below):
                   xonotic: game 0-2, AI 4-15   (CPU 3 stays idle: it is the SMT sibling of 2)
                   others : game 0-1, AI 2-15
                   --ai-cores auto  = every CPU that does not share a physical core with the game
Before every run the partition is checked (disjoint, no physical core split, using the REAL sibling
pairs from sysfs). The AI process gets OMP/MKL/AI_NUM_THREADS = size of its partition. The real
affinity masks are saved per run: game_affinity_*.txt (every game thread) and ai_affinity.txt.
--telemetry-cpu N pins cpu_log.py and the nvidia-smi sidecar to one fixed CPU (same N in all runs).
Models:            cnn and tinybert only (qwen is not run here)

Run it from the folder that holds run_game.py (next to your game data):
    python run_task.py                       # 5 runs per game, 240 s per run, all combinations
    python run_task.py --runs 3 --models cnn --intensities high mid --devices gpu
    python run_task.py --dry-run

Results:
    result_task/<model>_<intensity>_<device>/<game>/run_<k>/
        <mangohud>.csv (+ _summary.csv), nvidia_smi_<timestamp>.csv,
        ai_workload.log, ai_requests.csv, cpu_percore.csv, meta.json
    result_task/state.json   (progress; re-run the same command to resume)

Runs that did not reach the cooldown target within the timeout are still performed, but are
flagged "started_hot": true in meta.json and listed in state.json / the final summary.
"""
import argparse
import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime

from cpu_partition import auto_ai_cores, check_partition, count_cpus
from run_game import DEFAULT_GAME_CORES, GAMES_CONFIG, RAW_LOG_DIR  # game list + where MangoHud CSVs land

ALL_MODELS = ["cnn", "tinybert"]
ALL_INTENSITIES = ["high", "mid", "low", "idle"]
ALL_DEVICES = ["gpu", "cpu"]

AI_CORES_XONOTIC = "4-15"   # AI workload cores while the game is xonotic
AI_CORES_DEFAULT = "2-15"   # AI workload cores for every other game
GAME_CORES_XONOTIC = DEFAULT_GAME_CORES["xonotic"]   # "0-2"
GAME_CORES_DEFAULT = DEFAULT_GAME_CORES["glmark2"]   # "0-1"
AI_MAX_DURATION = 24 * 3600  # effectively "forever"; we stop the AI ourselves with SIGINT

CPU_LOG_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_log.py")


class RunError(Exception):
    """One run failed (AI died, never became ready, game script failed, ...). Move on to the next one."""


def restore_sigint():
    # Children must react to our SIGINT even if this script was started with SIGINT ignored.
    signal.signal(signal.SIGINT, signal.SIG_DFL)


# ---------------------------------------------------------------- CPU partition

def add_partition_args(p):
    """Pinning options, shared with run_task_ollama.py."""
    p.add_argument("--game-cores", default=None,
                   help="Game CPUs for ALL selected games (e.g. 0-3, 0,2,4 or 'unpinned'). Overrides the per-game defaults")
    p.add_argument("--ai-cores", default=None,
                   help="AI CPUs for ALL selected games, or 'auto' (= everything not sharing a physical core with the game)")
    p.add_argument("--game-cores-xonotic", default=GAME_CORES_XONOTIC, help=f"Game CPUs for xonotic (default: {GAME_CORES_XONOTIC})")
    p.add_argument("--game-cores-default", default=GAME_CORES_DEFAULT, help=f"Game CPUs for other games (default: {GAME_CORES_DEFAULT})")
    p.add_argument("--ai-cores-xonotic", default=AI_CORES_XONOTIC, help=f"AI CPUs while the game is xonotic (default: {AI_CORES_XONOTIC})")
    p.add_argument("--ai-cores-default", default=AI_CORES_DEFAULT, help=f"AI CPUs for other games (default: {AI_CORES_DEFAULT})")
    p.add_argument("--telemetry-cpu", type=int, default=None,
                   help="Pin cpu_log.py and the nvidia-smi sidecar to this CPU (use the same one in every condition)")


def cores_for(game, args):
    """(game_cores, ai_cores) for this game; resolves 'auto'."""
    xon = game == "xonotic"
    g = args.game_cores or (args.game_cores_xonotic if xon else args.game_cores_default)
    a = args.ai_cores or (args.ai_cores_xonotic if xon else args.ai_cores_default)
    if a == "auto":
        a = auto_ai_cores(g)
    return g, a


def partition_problems(games, args):
    out = []
    for g in games:
        gc, ac = cores_for(g, args)
        out += [f"[{g}] {pr}" for pr in check_partition(gc, ac, args.telemetry_cpu)]
    return out


def record_affinity(pid, path):
    """Save `taskset -a -c -p PID` (every thread's allowed CPUs) next to the run's results."""
    try:
        r = subprocess.run(["taskset", "-a", "-c", "-p", str(pid)], capture_output=True, text=True)
        text = r.stdout + r.stderr
    except OSError as e:
        text = f"taskset failed: {e}\n"
    with open(path, "w") as f:
        f.write(text)
    return text


# ---------------------------------------------------------------- temperatures

def get_gpu_temp():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, check=True)
        return int(r.stdout.strip().splitlines()[0])
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError, IndexError):
        return None


_CPU_SENSOR = None


def _find_cpu_sensor():
    """CPU package temp file in hwmon (k10temp = AMD, coretemp = Intel)."""
    for hw in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
        try:
            with open(f"{hw}/name") as f:
                name = f.read().strip()
            if name not in ("k10temp", "coretemp"):
                continue
            for lbl in sorted(glob.glob(f"{hw}/temp*_label")):
                with open(lbl) as f:
                    if f.read().strip() in ("Tctl", "Tdie", "Package id 0"):
                        return lbl.replace("_label", "_input")
            return f"{hw}/temp1_input"
        except OSError:
            continue
    return None


def get_cpu_temp():
    global _CPU_SENSOR
    if _CPU_SENSOR is None:
        _CPU_SENSOR = _find_cpu_sensor()
        if _CPU_SENSOR is None:
            return None
    try:
        with open(_CPU_SENSOR) as f:
            return int(f.read()) / 1000
    except (OSError, ValueError):
        return None


def wait_for_temps(gpu_target, cpu_target, poll_interval, timeout):
    """Block until GPU <= gpu_target and (if given) CPU <= cpu_target.
    Returns (reached, last_gpu_temp, last_cpu_temp)."""
    what = f"GPU ≤ {gpu_target}°C" + (f" and CPU ≤ {cpu_target}°C" if cpu_target is not None else "")
    print(f"[*] Cooling down: waiting for {what} ...")
    start = time.time()
    while True:
        g, c = get_gpu_temp(), get_cpu_temp()
        gpu_ok = g is not None and g <= gpu_target
        cpu_ok = cpu_target is None or (c is not None and c <= cpu_target)
        c_txt = f"{c:.0f}°C" if c is not None else "n/a"
        if gpu_ok and cpu_ok:
            print(f"[+] GPU {g}°C, CPU {c_txt} — ready.")
            return True, g, c
        print(f"    GPU {g}°C | CPU {c_txt} — waiting {poll_interval}s ...")
        if time.time() - start >= timeout:
            print(f"[!] Timeout ({timeout}s) reached — continuing anyway, this run is marked 'started hot'.")
            return False, g, c
        time.sleep(poll_interval)


# ---------------------------------------------------------------- planning / state

def build_combos(models, intensities, devices):
    return [(m, i, d) for m in models for i in intensities for d in devices]


def combo_name(c):
    return f"{c[0]}_{c[1]}_{c[2]}"


def run_key(combo, game, k):
    return f"{combo_name(combo)}/{game}/run_{k}"


def fmt_hms(sec):
    sec = int(sec)
    return f"{sec // 3600}h{(sec % 3600) // 60:02d}m"


def load_state(path):
    state = {"completed": [], "failed": {}, "hot": []}
    if os.path.exists(path):
        try:
            with open(path) as f:
                state.update(json.load(f))
        except (OSError, ValueError):
            print(f"[!] Could not read {path}; starting with empty state.")
    return state


def save_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def game_exe(cmd):
    """The real executable of a GAMES_CONFIG entry (skips a leading `taskset -c <cores>`)."""
    return cmd[3] if cmd[0] == "taskset" and len(cmd) > 3 else cmd[0]


def preflight(combos, args):
    problems = []
    if not os.path.isfile("run_game.py"):
        problems.append(f"run_game.py not found in {os.getcwd()} (run from the folder with the game scripts)")
    if not os.path.isfile(CPU_LOG_SCRIPT):
        problems.append(f"cpu_log.py not found next to run_task.py ({CPU_LOG_SCRIPT})")
    if not os.path.exists("/proc/stat"):
        problems.append("/proc/stat not found (per-core CPU logging needs Linux)")
    if not os.path.isfile(os.path.expanduser(args.ai_script)):
        problems.append(f"AI script not found: {args.ai_script} (use --ai-script /path/to/run_ai_workload.py)")

    for tool in ("nvidia-smi", "mangohud", "taskset"):
        if shutil.which(tool) is None:
            problems.append(f"'{tool}' not found in PATH")
    if shutil.which("nvidia-smi") and get_gpu_temp() is None:
        problems.append("nvidia-smi is installed but the GPU temperature could not be read")
    if not args.no_cpu_wait and get_cpu_temp() is None:
        problems.append("no CPU temperature sensor found (k10temp/coretemp in /sys/class/hwmon); "
                        "fix it or use --no-cpu-wait to cool down on GPU temperature only")

    for g, cmd in GAMES_CONFIG.items():
        exe = game_exe(cmd)
        found = (os.path.isfile(exe) and os.access(exe, os.X_OK)) if os.sep in exe else shutil.which(exe)
        if not found:
            problems.append(f"game '{g}': executable not found: {exe}")

    # Step 3 pinning rules: disjoint masks, no shared physical core, CPUs exist.
    problems += partition_problems(args.games, args)

    # The AI script silently falls back to CPU without CUDA -> every "gpu" run would secretly be a CPU run.
    if any(c[2] == "gpu" for c in combos):
        r = subprocess.run([args.ai_python, "-c", "import torch; print(torch.cuda.is_available())"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            problems.append(f"could not import torch with {args.ai_python} (see --ai-python)")
        elif r.stdout.strip() != "True":
            problems.append("CUDA is not available to PyTorch, but 'gpu' combinations were requested")
    return problems


# ---------------------------------------------------------------- AI workload

def start_ai(combo, game, log_path, req_csv, args):
    model, intensity, device = combo
    _, cores = cores_for(game, args)
    n = count_cpus(cores)  # thread cap = size of the AI partition (Step 3)
    env = dict(os.environ, OMP_NUM_THREADS=str(n), MKL_NUM_THREADS=str(n), AI_NUM_THREADS=str(n))
    ai_script = os.path.abspath(os.path.expanduser(args.ai_script))
    log = open(log_path, "w")
    proc = subprocess.Popen(
        ["taskset", "-c", cores,  # taskset execs, so proc.pid is the python process
         args.ai_python, "-u", ai_script, model, str(AI_MAX_DURATION), intensity,
         "--device", device, "--log-csv", os.path.abspath(req_csv), "--threads", str(n)],
        cwd=os.path.dirname(ai_script),  # its ./data (CIFAR-10) etc. stay next to the AI script
        stdout=log, stderr=subprocess.STDOUT,
        env=env,
        preexec_fn=restore_sigint,
    )
    print(f"[*] AI workload started (pid {proc.pid}) on cores {cores} with {n} threads: "
          f"{model}, intensity={intensity}, device={device}")
    return proc, log, cores


def stop_ai(proc, log):
    if proc.poll() is None:
        print("[*] Stopping AI workload ...")
        proc.send_signal(signal.SIGINT)  # run_ai_workload.py prints its summary and closes its CSV
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            print("[!] AI workload didn't exit in 30s — killing it.")
            proc.kill()
            proc.wait()
    log.close()
    print("[+] AI workload stopped.")


def ai_check(proc, where):
    if proc.poll() is not None:
        raise RunError(f"AI workload exited (code {proc.returncode}) {where}")


def wait_until_ready(proc, model, log_path, ready_timeout):
    print(f"[*] Waiting for the AI model to load (up to {ready_timeout}s) ...")
    deadline = time.time() + ready_timeout
    while True:
        ai_check(proc, "while loading its model")
        with open(log_path) as f:
            if f"Starting {model}" in f.read():
                print("[+] AI workload is loaded and sending requests.")
                return
        if time.time() > deadline:
            raise RunError(f"AI workload not ready {ready_timeout}s after start")
        time.sleep(2)


def solo_wait(proc, seconds):
    if seconds <= 0:
        return
    print(f"[*] AI runs alone for {seconds}s before the game starts ...")
    end = time.time() + seconds
    while time.time() < end:
        ai_check(proc, "during the AI-only period")
        time.sleep(max(0, min(2, end - time.time())))


def parse_ai_summary(log_path):
    out = {}
    try:
        with open(log_path) as f:
            text = f.read()
    except OSError:
        return out
    for key, label in (("total_requests", "Total Requests"), ("fulfilled", "Fulfilled"), ("failed", "Failed")):
        m = re.search(rf"^{label}: (\d+)", text, re.M)
        if m:
            out[key] = int(m.group(1))
    return out


# ---------------------------------------------------------------- per-core CPU logger

def start_cpu_log(out, args):
    cmd = [sys.executable, CPU_LOG_SCRIPT, "-i", str(args.cpu_interval), "-o", out]
    if args.telemetry_cpu is not None:
        cmd = ["taskset", "-c", str(args.telemetry_cpu)] + cmd  # taskset execs: proc.pid is the python process
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        start_new_session=True,  # a terminal Ctrl+C reaches only us; we stop it ourselves, in order
    )
    deadline = time.time() + 5
    try:
        while not os.path.exists(out):
            if proc.poll() is not None:
                raise RunError(f"cpu_log.py exited immediately (code {proc.returncode})")
            if time.time() > deadline:
                raise RunError("cpu_log.py did not start sampling within 5s")
            time.sleep(0.05)
    except BaseException:
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        raise
    print(f"[*] Per-core CPU logger started (pid {proc.pid}, {args.cpu_interval:g} ms)")
    return proc


def stop_cpu_log(proc):
    if proc is None:
        return
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)  # cpu_log.py flushes and closes its CSV on SIGINT
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            print("[!] cpu_log.py didn't exit in 10s — killing it (tail of the CSV may be lost).")
            proc.kill()
            proc.wait()
        print("[+] Per-core CPU logger stopped.")
    else:
        print(f"[!] cpu_log.py had already exited (code {proc.returncode}); its CSV may be incomplete.")


# ---------------------------------------------------------------- the game (run_game.py)

def signal_session(sid, sig):
    """Signal EVERY process in session `sid` (`timeout`/`taskset`/mangohud children included)."""
    try:
        subprocess.run(["pkill", f"-{int(sig)}", "-s", str(sid)], check=False)
    except FileNotFoundError:
        try:
            os.killpg(sid, sig)
        except ProcessLookupError:
            pass


def session_alive(sid):
    try:
        return subprocess.run(["pgrep", "-s", str(sid)], capture_output=True).returncode == 0
    except FileNotFoundError:
        return False


def stop_game(gp):
    """Ctrl+C-equivalent for the whole run_game.py -> mangohud -> game tree (no-op if already finished)."""
    sid = gp.pid  # started with start_new_session=True, so its pid is the session id
    if gp.poll() is None or session_alive(sid):
        print("[*] Stopping run_game.py (and the game it is running) ...")
        signal_session(sid, signal.SIGINT)
        try:
            gp.wait(timeout=30)
        except subprocess.TimeoutExpired:
            print("[!] run_game.py didn't exit in 30s — killing it.")
            signal_session(sid, signal.SIGKILL)
            gp.wait()
        for _ in range(10):
            if not session_alive(sid):
                return
            time.sleep(0.5)
        signal_session(sid, signal.SIGKILL)


def run_game(game, args, ai_proc):
    gc, ac = cores_for(game, args)
    cmd = [sys.executable, "run_game.py", game, str(args.duration), "--padding", "0",
           "--game-cores", gc, "--ai-cores", ac]
    if args.telemetry_cpu is not None:
        cmd += ["--telemetry-cpu", str(args.telemetry_cpu)]
    print(f"[*] Calling: {' '.join(cmd)}")
    gp = subprocess.Popen(cmd, start_new_session=True, preexec_fn=restore_sigint)
    try:
        while gp.poll() is None:
            ai_check(ai_proc, "while the game was running")
            try:
                gp.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
        if gp.returncode != 0:
            raise RunError(f"run_game.py exited with code {gp.returncode}")
    finally:
        stop_game(gp)


# ---------------------------------------------------------------- collecting results

def snapshot_raw(game):
    d = os.path.join(RAW_LOG_DIR, game)
    os.makedirs(d, exist_ok=True)
    return set(os.listdir(d))


def collect_csvs(before, game, rdir):
    """Move the files this run created in mangohud_raw/<game>/ into rdir.
    Returns the number of real MangoHud CSVs (summary and nvidia_smi files not counted)."""
    src = os.path.join(RAW_LOG_DIR, game)
    n_mango = 0
    for fname in sorted(set(os.listdir(src)) - before):
        moved = os.path.join(rdir, fname)
        shutil.move(os.path.join(src, fname), moved)
        if (fname.endswith(".csv") and not fname.endswith("_summary.csv")
                and not fname.startswith("nvidia_smi") and os.path.getsize(moved) > 0):
            n_mango += 1
    return n_mango


# ---------------------------------------------------------------- one run

def run_one(combo, game, k, args):
    model, intensity, device = combo
    name = combo_name(combo)
    rdir = os.path.join(args.results_dir, name, game, f"run_{k}")
    if os.path.exists(rdir):  # leftover from an interrupted/failed attempt: keep it, don't mix
        os.rename(rdir, f"{rdir}_prev_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(rdir)
    log_path = os.path.join(rdir, "ai_workload.log")
    req_csv = os.path.join(rdir, "ai_requests.csv")
    cpu_csv = os.path.join(rdir, "cpu_percore.csv")
    meta_path = os.path.join(rdir, "meta.json")
    meta = {"combo": name, "model": model, "intensity": intensity, "device": device,
            "game": game, "run": k, "duration_s": args.duration, "status": "incomplete",
            "started": datetime.now().isoformat(timespec="seconds")}

    # 1) cool down (nothing of ours is running now, so this is a true cooldown)
    reached, g, c = wait_for_temps(args.gpu_target, None if args.no_cpu_wait else args.cpu_target,
                                   args.poll_interval, args.cooldown_timeout)
    meta.update(started_hot=not reached, start_gpu_temp=g,
                start_cpu_temp=round(c, 1) if c is not None else None,
                gpu_target=args.gpu_target, cpu_target=None if args.no_cpu_wait else args.cpu_target)
    save_json(meta_path, meta)

    before = snapshot_raw(game)
    proc, log, cores = start_ai(combo, game, log_path, req_csv, args)
    meta.update(ai_cores=cores, game_cores=cores_for(game, args)[0], ai_threads=count_cpus(cores),
                telemetry_cpu=args.telemetry_cpu)
    cpu_proc = None
    n_mango = 0
    try:
        wait_until_ready(proc, model, log_path, args.ready_timeout)
        record_affinity(proc.pid, os.path.join(rdir, "ai_affinity.txt"))  # every AI thread must show `cores`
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
    p = argparse.ArgumentParser(description="Per-run AI workload + game benchmark with GPU/CPU cooldown.")
    p.add_argument("--runs", type=int, default=5, help="Runs per game per combination (default: 5)")
    p.add_argument("--duration", type=int, default=240, help="Seconds per game run (default: 240)")
    p.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS)
    p.add_argument("--intensities", nargs="+", choices=ALL_INTENSITIES, default=ALL_INTENSITIES)
    p.add_argument("--devices", nargs="+", choices=ALL_DEVICES, default=ALL_DEVICES)
    p.add_argument("--games", nargs="+", choices=list(GAMES_CONFIG), default=list(GAMES_CONFIG),
                   help="Games to run (default: all games in GAMES_CONFIG)")
    add_partition_args(p)
    p.add_argument("--gpu-target", type=float, default=50, help="GPU temp to reach before each run (default: 50)")
    p.add_argument("--cpu-target", type=float, default=50, help="CPU temp to reach before each run (default: 50)")
    p.add_argument("--no-cpu-wait", action="store_true", help="Cool down on GPU temperature only")
    p.add_argument("--cooldown-timeout", type=int, default=600,
                   help="Max seconds to wait for the cooldown; then the run starts 'hot' (default: 600)")
    p.add_argument("--poll-interval", type=int, default=5)
    p.add_argument("--ai-solo-wait", type=int, default=120,
                   help="Seconds the AI runs alone after loading, before the game starts (default: 120)")
    p.add_argument("--ready-timeout", type=int, default=300,
                   help="Max seconds for the AI model to finish loading (default: 300)")
    p.add_argument("--ai-script", default="run_ai_workload.py", help="Path to run_ai_workload.py")
    p.add_argument("--ai-python", default=sys.executable,
                   help="Python used to run the AI script, e.g. a venv with torch (default: this Python)")
    p.add_argument("--results-dir", default="result_task", help="Where everything is saved (default: ./result_task)")
    p.add_argument("--cpu-interval", type=float, default=30, help="Per-core CPU sampling interval in ms (default: 30)")
    p.add_argument("--fresh", action="store_true", help="Ignore saved progress and redo every run")
    p.add_argument("--dry-run", action="store_true", help="Only print the plan")
    p.add_argument("--skip-preflight", action="store_true", help="Skip the startup sanity checks")
    args = p.parse_args()

    args.results_dir = os.path.abspath(args.results_dir)
    combos = build_combos(args.models, args.intensities, args.devices)
    all_runs = [(c, g, k) for c in combos for g in args.games for k in range(1, args.runs + 1)]
    os.makedirs(args.results_dir, exist_ok=True)
    state_path = os.path.join(args.results_dir, "state.json")
    state = {"completed": [], "failed": {}, "hot": []} if args.fresh else load_state(state_path)
    pending = [r for r in all_runs if run_key(*r) not in state["completed"]]

    per_run = args.ai_solo_wait + args.duration + 20
    print("=" * 60)
    print(f"[*] {len(combos)} combinations x {len(args.games)} games x {args.runs} runs = {len(all_runs)} runs "
          f"({len(all_runs) - len(pending)} already done, {len(pending)} to run)")
    print(f"[*] Games: {', '.join(args.games)}")
    for g in args.games:
        gc, ac = cores_for(g, args)
        print(f"[*] {g}: game CPUs {gc}, AI CPUs {ac} ({count_cpus(ac)} AI threads)")
    if args.telemetry_cpu is not None:
        print(f"[*] cpu_log.py and nvidia-smi sidecar pinned to CPU {args.telemetry_cpu}")
    print(f"[*] Cooldown before every run: GPU ≤ {args.gpu_target:g}°C"
          + ("" if args.no_cpu_wait else f" and CPU ≤ {args.cpu_target:g}°C")
          + f" (timeout {args.cooldown_timeout}s)")
    print(f"[*] Estimated: >= {fmt_hms(per_run * len(pending))} (cooldowns and model loading not included)")
    print(f"[*] Results: {args.results_dir}")
    print("=" * 60)
    if args.dry_run or not pending:
        return

    if not args.skip_preflight:
        problems = preflight(sorted({r[0] for r in pending}), args)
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
