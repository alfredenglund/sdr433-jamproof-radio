"""Week 50 measurement: PER/BER without protection vs J/S and vs SNR, over the cable.

AI-written test code. Runs both sweeps (B receives, A sends), saves a CSV per
sweep in results/ and plots them to results/per_ber_<sweep>.png.

  python measure.py                 both sweeps, 50 frames per level (~6 min)
  python measure.py -n 30 jam       quick: J/S sweep only, 30 frames per level
  python measure.py --plot results/linktest_jam_....csv     re-plot a saved CSV
"""

import argparse
import csv
import os
import subprocess
import sys
import threading

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SWEEPS = {
    "jam": [-20, -10, -8, -6, -4, -2, 0],         # J/S, dB
    "snr": [0, -12, -16, -18, -20, -22, -26],     # signal below normal, dB (SNR ~ 24 dB + step)
}
PY = sys.executable


def run_sweep(mode, n):
    os.makedirs("results", exist_ok=True)
    rx = subprocess.Popen([PY, "-u", "trx.py", "B", "--test"], stdout=subprocess.PIPE,
                          stderr=open(f"results/rx_{mode}_errors.log", "w"), text=True)
    ready, saved = threading.Event(), []

    def relay():                                        # show B's table live, catch READY / SAVED
        for line in rx.stdout:
            line = line.rstrip()
            if line == "READY":
                ready.set()
            elif line.startswith("SAVED "):
                saved.append(line[6:])
            else:
                print("B |", line, flush=True)
    threading.Thread(target=relay, daemon=True).start()
    if not ready.wait(60):
        rx.kill()
        sys.exit("box B did not start")

    levels = [str(v) for v in SWEEPS[mode]]
    subprocess.run([PY, "-u", "trx.py", "A", "--test", f"--{mode}", *levels, "-n", str(n)],
                   stderr=subprocess.DEVNULL)
    try:
        rx.wait(timeout=30)                              # B exits after DONE (or by itself if DONE is lost)
    except subprocess.TimeoutExpired:
        rx.kill()                                        # DONE lost: B's CSV is still saved per level
    return saved[0] if saved else None


def plot(path):
    rows = list(csv.DictReader(open(path)))
    mode = rows[0]["mode"]
    if mode == "jam":
        x = [float(r["set_db"]) for r in rows]
        xlabel = "J/S (dB)"
    else:
        # SNR = SNR measured at the strongest step, minus how far each step lowered the TX
        # power. Steps where nothing got through have no measurement of their own.
        ref = max((r for r in rows if r["measured_snr_db"] != "nan"), key=lambda r: float(r["set_db"]))
        x = [float(ref["measured_snr_db"]) + float(r["set_db"]) - float(ref["set_db"]) for r in rows]
        xlabel = "SNR in 48 kHz (dB)"
    per = [float(r["per"]) for r in rows]
    ber = [float(r["ber"]) for r in rows]

    blue, ink, muted, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    for ax, y, ylabel in ((a1, per, "Packet error rate"), (a2, ber, "Bit error rate")):
        ax.plot(x, y, color=blue, lw=2, marker="o", ms=6, mec="white", mew=1.5)
        ax.set_xlabel(xlabel, color=ink)
        ax.set_ylabel(ylabel, color=ink)
        ax.grid(True, color=grid, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(muted)
        ax.tick_params(colors=muted)
    a1.set_ylim(-0.03, 1.03)
    if any(b > 0 for b in ber):
        a2.set_yscale("log")                             # zero-error points can't show on a log axis
        a2.lines[0].set_data([v for v, b in zip(x, ber) if b > 0], [b for b in ber if b > 0])
    else:
        a2.set_ylim(0, 0.01)
    a2.text(0.02, 0.97, "BER over detected frames only", transform=a2.transAxes,
            va="top", color=muted, fontsize=9)
    title = "No protection: error rate vs jammer strength" if mode == "jam" else \
            "No protection: error rate vs signal-to-noise ratio"
    fig.suptitle(title, color=ink)
    fig.tight_layout()
    out = path.rsplit("_", 1)[0].replace("linktest_", "per_ber_") + ".png"
    fig.savefig(out, dpi=150)
    print(f"plot: {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="week 50 PER/BER measurement")
    ap.add_argument("sweeps", nargs="*", help="jam and/or snr (default: both)")
    ap.add_argument("-n", type=int, default=50, help="frames per level")
    ap.add_argument("--plot", help="only re-plot this CSV")
    a = ap.parse_args()
    if a.plot:
        plot(a.plot)
        sys.exit()
    for mode in a.sweeps or list(SWEEPS):
        if mode not in SWEEPS:
            sys.exit(f"unknown sweep {mode}")
        print(f"\n=== {mode} sweep, {a.n} frames per level ===", flush=True)
        path = run_sweep(mode, a.n)
        if path:
            print(f"csv:  {path}")
            plot(path)
        else:
            print("no results from B")
