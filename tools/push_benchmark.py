#!/usr/bin/env python3
"""
push_benchmark.py
=================
Push-robustness benchmark: how hard can each controller be pushed?

For every controller, push direction and force, the robot is pushed for
0.1 s at several moments spread evenly over one step period (the phase of
the gait matters a lot: a push just before touchdown is much easier to
absorb than one at lift-off). A run counts as a success when the robot is
still walking at the end. The success rate over the phases is reported.

Controllers compared
--------------------
    ik      : main.py      analytical IK + position servos + DCM stepping
    wbc     : main_wbc.py  whole-body QP, with double support (default)
    wbc_nods: main_wbc.py  whole-body QP, double support switched off

Usage
-----
    python tools/push_benchmark.py                 # full grid (slow, ~20 min on 4 cores)
    python tools/push_benchmark.py --quick         # small grid for a smoke test
    python tools/push_benchmark.py --jobs 8
    python tools/push_benchmark.py --from-csv      # redraw the plot from the saved CSV

Writes assets/push_benchmark.png and assets/push_benchmark.csv and prints a
Markdown table (paste it into the README).
"""

import argparse
import csv
import itertools
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CONTROLLERS = {
    "ik": ["main.py", "--speed", "0"],
    "wbc": ["main_wbc.py"],
    "wbc_nods": ["main_wbc.py", "--ds-ratio", "0"],
}
LABELS = {"ik": "IK + servos", "wbc": "WBC + double support", "wbc_nods": "WBC, no double support"}


def run_one(ctrl, axis, force, t_push, sim_time):
    cmd = [sys.executable, str(ROOT / CONTROLLERS[ctrl][0]), *CONTROLLERS[ctrl][1:],
           "--headless", "--no-plot", "--time", f"{sim_time}",
           "--push", f"{force}", "--push-axis", axis, "--push-time", f"{t_push:.3f}"]
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=1800)
    return "WALKED / STAYED UP" in out.stdout


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="2 forces x 2 phases only")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--controllers", nargs="+", default=list(CONTROLLERS), choices=list(CONTROLLERS))
    ap.add_argument("--forces", nargs="+", type=float, default=[5, 10, 15, 20, 25, 30])
    ap.add_argument("--phases", type=int, default=5, help="push moments per step period")
    ap.add_argument("--step-period", type=float, default=0.45)
    ap.add_argument("--t0", type=float, default=6.0, help="first push time [s]")
    ap.add_argument("--time", type=float, default=9.0, help="simulated time per run [s]")
    ap.add_argument("--out", default=str(ROOT / "assets" / "push_benchmark"))
    ap.add_argument("--from-csv", action="store_true", help="only redraw the plot from OUT.csv")
    args = ap.parse_args(argv)
    if args.quick:
        args.forces, args.phases = [5, 20], 2
    if args.from_csv:
        rate = {}
        with open(args.out + ".csv") as fh:
            for row in csv.DictReader(fh):
                rate[(row["controller"], row["axis"], float(row["force_N"]))] = float(row["success_rate"])
        ctrls = [c for c in CONTROLLERS if any(k[0] == c for k in rate)]
        forces = sorted({k[2] for k in rate})
        plot(rate, ctrls, forces, args.out)
        return

    times = [args.t0 + i * args.step_period / args.phases for i in range(args.phases)]
    grid = list(itertools.product(args.controllers, ("lat", "fwd"), args.forces, times))
    print(f"{len(grid)} runs on {args.jobs} workers ...", flush=True)
    with ThreadPoolExecutor(args.jobs) as pool:
        ok = list(pool.map(lambda g: run_one(*g, args.time), grid))

    rate = {}
    for (c, ax, f, _), success in zip(grid, ok):
        rate.setdefault((c, ax, f), []).append(success)
    rate = {k: sum(v) / len(v) for k, v in rate.items()}

    with open(args.out + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["controller", "axis", "force_N", "success_rate"])
        for (c, ax, f), r in sorted(rate.items()):
            w.writerow([c, ax, f, f"{r:.2f}"])

    # Markdown table: success rate per force
    for ax in ("lat", "fwd"):
        print(f"\n**{'Lateral' if ax == 'lat' else 'Forward'} push, 0.1 s** "
              f"(robot still walking, out of {args.phases} push moments)\n")
        print("| Controller | " + " | ".join(f"{f:g} N" for f in args.forces) + " |")
        print("|---|" + "---|" * len(args.forces))
        for c in args.controllers:
            cells = [f"{rate[(c, ax, f)] * 100:.0f} %" for f in args.forces]
            print(f"| {LABELS[c]} | " + " | ".join(cells) + " |")

    plot(rate, args.controllers, args.forces, args.out)


def plot(rate, controllers, forces, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    styles = {"ik": ("o", "-", -0.4), "wbc": ("s", "-", 0.0), "wbc_nods": ("^", "--", 0.4)}
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for a, ax in zip(axs, ("lat", "fwd")):
        for c in controllers:
            mk, ls, dx = styles[c]
            a.plot([f + dx for f in forces], [rate[(c, ax, f)] * 100 for f in forces],
                   marker=mk, linestyle=ls, label=LABELS[c])
        a.set_title(f"{'Lateral' if ax == 'lat' else 'Forward'} push (0.1 s)")
        a.set_xlabel("push force [N]")
        a.set_xticks(forces)
        a.grid(alpha=0.3)
    axs[0].set_ylabel("still walking [%]")
    axs[0].set_ylim(-5, 105)
    axs[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out + ".png", dpi=130)
    print(f"\nplot: {out}.png")


if __name__ == "__main__":
    main()
