#!/usr/bin/env python3
"""Shared helpers for the CPU-partition experiments (Step 3: pinning).

* parse_cpulist / format_cpulist / count_cpus : "0-3,6" <-> {0,1,2,3,6}
* sibling_groups()   : physical cores (sets of logical CPUs) read from sysfs, i.e. the REAL SMT pairs
* check_partition()  : game / AI / telemetry masks must be valid, disjoint and must not split a physical core
* auto_ai_cores()    : every CPU that does not share a physical core with the game

Command line:  ./cpu_partition.py 0-2 4-15 [TELEMETRY_CPU]   -> prints OK or the problems
"""
import glob
import os


def parse_cpulist(s):
    """'2-15' -> {2..15}; '0,2-4' -> {0,2,3,4}."""
    cpus = set()
    for part in str(s).strip().split(","):
        if part:
            a, _, b = part.partition("-")
            cpus.update(range(int(a), int(b or a) + 1))
    return cpus


def format_cpulist(cpus):
    """{0,1,2,3,6} -> '0-3,6'."""
    cpus = sorted(cpus)
    out, i = [], 0
    while i < len(cpus):
        j = i
        while j + 1 < len(cpus) and cpus[j + 1] == cpus[j] + 1:
            j += 1
        out.append(str(cpus[i]) if i == j else f"{cpus[i]}-{cpus[j]}")
        i = j + 1
    return ",".join(out)


def count_cpus(s):
    return len(parse_cpulist(s))


def is_unpinned(s):
    return s is None or str(s).strip().lower() in ("", "unpinned", "none")


def sibling_groups():
    """Physical cores as frozensets of logical CPUs, from
    /sys/devices/system/cpu/cpuN/topology/thread_siblings_list.
    If sysfs is unreadable every CPU is its own group (split-core checks then cannot fire)."""
    groups = set()
    for p in glob.glob("/sys/devices/system/cpu/cpu[0-9]*/topology/thread_siblings_list"):
        try:
            with open(p) as f:
                groups.add(frozenset(parse_cpulist(f.read())))
        except (OSError, ValueError):
            pass
    if not groups:
        groups = {frozenset({c}) for c in range(os.cpu_count() or 1)}
    return groups


def all_cpus():
    return set(range(os.cpu_count() or 1))


def auto_ai_cores(game_cores):
    """All CPUs that neither belong to the game nor share a physical core with it."""
    g = parse_cpulist(game_cores)
    banned = set(g)
    for grp in sibling_groups():
        if grp & g:
            banned |= grp
    return format_cpulist(all_cpus() - banned)


def check_partition(game_cores, ai_cores=None, telemetry_cpu=None):
    """Return a list of problem strings (empty = clean partition).
    game_cores may be 'unpinned' (then only the validity of the other masks is checked)."""
    problems = []
    valid = all_cpus()
    groups = sibling_groups()
    game = None if is_unpinned(game_cores) else parse_cpulist(game_cores)
    others = []
    if not is_unpinned(ai_cores):
        others.append(("AI", parse_cpulist(ai_cores), ai_cores))
    if telemetry_cpu is not None:
        others.append(("telemetry", {int(telemetry_cpu)}, str(telemetry_cpu)))

    named = ([("game", game, game_cores)] if game is not None else []) + others
    for name, cpus, txt in named:
        if not cpus <= valid:
            problems.append(f"{name} cores '{txt}' include CPUs that do not exist "
                            f"(this machine has CPUs 0-{max(valid)})")
    if game is None:
        return problems
    for name, cpus, txt in others:
        if game & cpus:
            problems.append(f"game ({game_cores}) and {name} ({txt}) share logical CPUs "
                            f"{format_cpulist(game & cpus)}")
            continue
        for grp in groups:
            if len(grp) > 1 and grp & game and grp & cpus:
                problems.append(f"physical core {format_cpulist(grp)} is split between game ({game_cores}) "
                                f"and {name} ({txt}); give whole physical cores to each side")
    return problems


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("usage: cpu_partition.py GAME_CORES AI_CORES [TELEMETRY_CPU]")
        sys.exit(2)
    probs = check_partition(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    print("OK" if not probs else "\n".join(probs))
    sys.exit(1 if probs else 0)
