#!/usr/bin/env python3
import argparse
import os
import signal
import subprocess
import sys
import time

from cpu_partition import check_partition, format_cpulist, is_unpinned, parse_cpulist

# --- Game Executable Configurations ---
# NOTE: no `taskset` in here any more. The game's CPUs come from --game-cores (or DEFAULT_GAME_CORES),
# so the same file serves every partition condition (GP-m, A-m, B-m, C, unpinned).
GAMES_CONFIG = {
    "xonotic": [
        "/run/media/tanish/New Volume/RnD_project/xonotic/xonotic/all",
        "run",
        "sdl",
        "+vid_width",
        "1920",
        "+vid_height",
        "1080",
        "+nextdemo",
        "quit",
        "+playdemo",
        "demos/rnd_demo.dem",
        "+cl_maxfps",
        "0",
    ],
    "glmark2": ["glmark2", "--size", "1920x1080"],
    "luanti": [
        "/run/media/tanish/New Volume/RnD_project/luanti/bin/luanti",
        "--go",
        "--random-input",
    ],
    "supertuxkart": [
        "supertuxkart",
        "--demo-mode=1",
        "--demo-laps=100",
        "--demo-karts=8",
        "--screensize=1920x1080",
    ],
}

# Same masks the old hard-coded taskset entries used. Override with --game-cores.
DEFAULT_GAME_CORES = {
    "xonotic": "0-2",
    "glmark2": "0-1",
    "luanti": "0-1",
    "supertuxkart": "0-1",
}

BASE_DIR = os.getcwd()
RAW_LOG_DIR = os.path.join(BASE_DIR, "mangohud_raw")
DEFAULT_PADDING_SEC = 10
DEFAULT_NVIDIA_PCI = "0000:01:00.0"  # from your nvidia-smi Bus-Id
AFFINITY_CHECK_DELAY = 5  # seconds after launch when the game's real affinity is read back
os.makedirs(RAW_LOG_DIR, exist_ok=True)


def read_session_affinity(sid):
    """[(pid, tid, comm, cpus_allowed_list)] for every thread of every process in session `sid`."""
    rows = []
    r = subprocess.run(["pgrep", "-s", str(sid)], capture_output=True, text=True)
    for pid in r.stdout.split():
        try:
            tids = os.listdir(f"/proc/{pid}/task")
        except OSError:
            continue
        for tid in tids:
            comm = cpus = None
            try:
                with open(f"/proc/{pid}/task/{tid}/status") as f:
                    for line in f:
                        if line.startswith("Name:"):
                            comm = line.split(None, 1)[1].strip()
                        elif line.startswith("Cpus_allowed_list:"):
                            cpus = line.split(":", 1)[1].strip()
            except OSError:
                continue
            if cpus:
                rows.append((pid, tid, comm, cpus))
    return rows


def verify_game_affinity(sid, expected, path):
    """Read back the affinity of every game thread, save it to `path`, warn on any mismatch.
    expected = the --game-cores string, or None when the game is deliberately unpinned.
    Returns the number of threads whose mask differs from `expected`."""
    rows = read_session_affinity(sid)
    exp = None if is_unpinned(expected) else parse_cpulist(expected)
    bad = [r for r in rows if exp is not None and parse_cpulist(r[3]) != exp]
    masks = sorted({r[3] for r in rows})
    with open(path, "w") as f:
        f.write(f"expected: {expected if exp is not None else 'unpinned (no check)'}\n")
        f.write(f"threads: {len(rows)}   distinct masks: {', '.join(masks) or 'none found'}\n")
        f.write(f"status: {'OK' if not bad and rows else 'MISMATCH' if bad else 'NO THREADS FOUND'}\n")
        f.write("pid tid comm cpus_allowed_list\n")
        for r in rows:
            f.write(" ".join(r) + "\n")
    if not rows:
        print("[!] Affinity check: no game threads found in the session (game already exited?).")
    elif bad:
        print(f"[!] AFFINITY MISMATCH: {len(bad)}/{len(rows)} game threads are not restricted to {expected}:")
        for r in bad[:10]:
            print(f"      pid {r[0]} tid {r[1]} {r[2]}: {r[3]}")
    else:
        print(f"[+] Affinity OK: all {len(rows)} game threads restricted to {expected if exp is not None else masks}.")
    return len(bad)


def main():
    parser = argparse.ArgumentParser(
        description="Run a single game benchmark using MangoHud."
    )
    parser.add_argument(
        "game_name",
        type=str,
        choices=list(GAMES_CONFIG.keys()),
        help="Name of the game to run",
    )
    parser.add_argument(
        "duration", type=int, help="Execution duration in seconds"
    )
    parser.add_argument(
        "--padding",
        type=int,
        default=DEFAULT_PADDING_SEC,
        help="Padding delay (seconds) before and after run",
    )
    parser.add_argument(
        "--game-cores",
        type=str,
        default=None,
        help="CPUs the game (and all its threads) may use, e.g. 0-3 or 0,2,4, or 'unpinned'. "
             "Default: DEFAULT_GAME_CORES[game] (xonotic 0-2, others 0-1)",
    )
    parser.add_argument(
        "--ai-cores",
        type=str,
        default=None,
        help="CPUs the AI uses. Only used to check the partition (disjoint, no shared physical core) "
             "before the game starts",
    )
    parser.add_argument(
        "--telemetry-cpu",
        type=int,
        default=None,
        help="Pin the nvidia-smi sidecar to this one CPU (keep the same CPU in every condition)",
    )
    parser.add_argument(
        "--pci-dev",
        type=str,
        default=None,
        help="Optional: pin MangoHud to one GPU, e.g. 0000:01:00.0 (can reduce HUD data)",
    )
    parser.add_argument(
        "--gpu-list",
        type=str,
        default="0",
        help='MangoHud gpu_list (default: 0). Use "" to disable',
    )
    parser.add_argument(
        "--debug", action="store_true", help="Enable MangoHud debug logging"
    )
    args = parser.parse_args()

    game_cores = args.game_cores if args.game_cores is not None else DEFAULT_GAME_CORES[args.game_name]
    if not is_unpinned(game_cores):
        game_cores = format_cpulist(parse_cpulist(game_cores))  # normalise, e.g. "0,1,2" -> "0-2"

    # Fail before launching anything if the partition is not clean.
    problems = check_partition(game_cores, args.ai_cores, args.telemetry_cpu)
    if problems:
        print("[!] Bad CPU partition:")
        for p in problems:
            print(f"    - {p}")
        sys.exit(2)

    # PRIME render offload: "1" ENABLES offload to the NVIDIA GPU
    env = os.environ.copy()
    env["__NV_PRIME_RENDER_OFFLOAD"] = "1"
    env["__GLX_VENDOR_LIBRARY_NAME"] = "nvidia"

    out_dir = os.path.join(RAW_LOG_DIR, args.game_name)
    os.makedirs(out_dir, exist_ok=True)

    # Log for less than the kill time so the CSV is flushed before termination
    log_duration = max(1, args.duration - 10)

    mango_opts = [
        "autostart_log=1",
        f"log_duration={log_duration}",
        "log_interval=100",
        f"output_folder={out_dir}",
        "cpu_stats",
        "gpu_stats",
        "cpu_temp",
        "gpu_temp",
        "cpu_power",
        "gpu_power",
        "gpu_core_clock",
        "gpu_mem_clock",
        "vram",
        "ram",
        "core_stats",
    ]
    if args.pci_dev:
        mango_opts.append(f"pci_dev={args.pci_dev}")
    if args.gpu_list:
        mango_opts.append(f"gpu_list={args.gpu_list}")
    env["MANGOHUD_CONFIG"] = ",".join(mango_opts)
    if args.debug:
        env["MANGOHUD_LOG_LEVEL"] = "debug"

    # Launch mangohud directly (no timeout binary, it breaks NVML sensor reading).
    # taskset sits between mangohud and the game: it execs the game, so every game thread inherits the mask.
    pin = [] if is_unpinned(game_cores) else ["taskset", "-c", game_cores]
    game_cmd = ["mangohud"] + pin + GAMES_CONFIG[args.game_name]

    if args.padding > 0:
        print(f"[*] Pre-run padding: waiting {args.padding}s...")
        time.sleep(args.padding)

    print(
        f"[*] Starting {args.game_name} on CPUs {game_cores} "
        f"(kill at {args.duration}s, MangoHud logging {log_duration}s)..."
    )

    # New session so we can kill the whole process tree
    game_proc = subprocess.Popen(game_cmd, env=env, start_new_session=True)

    print(f"the game pid {game_proc.pid }")
    # Sidecar GPU logger: reads NVIDIA stats directly via NVML,
    # independent of MangoHud's GPU detection (its CSV may only log the iGPU)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    smi_csv = open(os.path.join(out_dir, f"nvidia_smi_{stamp}.csv"), "w")
    smi_cmd = [
        "nvidia-smi",
        "--query-gpu=timestamp,utilization.gpu,temperature.gpu,power.draw,clocks.gr,clocks.mem,memory.used",
        "--format=csv",
        "-lms",
        "100",
    ]
    if args.telemetry_cpu is not None:
        smi_cmd = ["taskset", "-c", str(args.telemetry_cpu)] + smi_cmd
    smi_proc = subprocess.Popen(
        smi_cmd,
        stdout=smi_csv,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )

    try:
        try:
            game_proc.wait(timeout=min(AFFINITY_CHECK_DELAY, args.duration))
        except subprocess.TimeoutExpired:
            # Game is up: read back what the kernel really allows its threads to run on.
            verify_game_affinity(game_proc.pid, game_cores, os.path.join(out_dir, f"game_affinity_{stamp}.txt"))
            game_proc.wait(timeout=max(0.1, args.duration - AFFINITY_CHECK_DELAY))

    except subprocess.TimeoutExpired:
        print(
            f"[*] Duration ({args.duration}s) reached, terminating {args.game_name}..."
        )
        try:
            os.killpg(game_proc.pid, signal.SIGINT)
            game_proc.wait(timeout=10)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(game_proc.pid, signal.SIGKILL)
                game_proc.wait()
            except ProcessLookupError:
                pass

    # Give MangoHud a moment to flush the CSV
    time.sleep(3)

    # Stop the sidecar GPU logger
    smi_proc.terminate()
    try:
        smi_proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        smi_proc.kill()
    smi_csv.close()

    print(f"[+] Finished {args.game_name} run. Logs saved in {out_dir}")

    if args.padding > 0:
        print(f"[*] Post-run padding: waiting {args.padding}s...")
        time.sleep(args.padding)


if __name__ == "__main__":
    main()
