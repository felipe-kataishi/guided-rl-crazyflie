#!/usr/bin/env python3
"""Merge the memory, bench and flight results into one table.

Reads whichever of these exist and joins them on the variant tag:

    results/memory_usage.csv     build_variants.py
    results/inference_bench.csv  bench_onboard.py
    results/flight_*.csv         fly_hover.py  (per-tick samples, aggregated here)

Writes results/summary.csv and prints a LaTeX booktabs table ready to drop into
the paper.

Usage
-----
    python3 summarize.py [--flight results/flight_20260101_120000.csv]
"""

import argparse
import csv
import glob
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PAG_DIR = os.path.dirname(HERE)
RESULTS = os.path.join(PAG_DIR, "results")

sys.path.insert(0, PAG_DIR)
from pag_variants import MEASURED_VARIANTS  # noqa: E402

#: Crazyflie 2.1 budgets.  The STM32F405RG has 1 MiB of flash, but the first
#: 16 KiB hold the bootloader, so the application linker script only gets
#: 1008 KiB -- these are the MEM_SIZE_* values in the firmware's Makefile.
FLASH_BUDGET = 1008 * 1024      # 1 032 192 B
RAM_BUDGET = 128 * 1024         # 131 072 B
CCM_BUDGET = 64 * 1024          # 65 536 B

#: One policy update must fit inside one 1 kHz stabilizer tick, because that is
#: where it runs; the 60 Hz period is the looser budget of the two.
TICK_US = 1e6 / 1000.0
PERIOD_US = 1e6 / 60.0


def read_csv(path):
    if not path or not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def to_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def aggregate_flight(rows):
    """Per-variant statistics over the in-flight per-tick samples."""
    buckets = {}
    for row in rows:
        tag = row.get("variant_tag")
        us = to_float(row.get("us_tot"))
        if not tag or us is None or us <= 0:
            continue
        buckets.setdefault(tag, {"us": [], "err": []})["us"].append(us)
        x, y, z = (to_float(row.get(k)) for k in ("x", "y", "z"))
        tx, ty, tz = (to_float(row.get(k)) for k in ("target_x", "target_y", "target_z"))
        if None not in (x, y, z, tx, ty, tz):
            err = ((x - tx) ** 2 + (y - ty) ** 2 + (z - tz) ** 2) ** 0.5
            buckets[tag]["err"].append(err)

    out = {}
    for tag, data in buckets.items():
        us = sorted(data["us"])
        entry = {
            "n": len(us),
            "us_mean": statistics.mean(us),
            "us_p95": us[int(0.95 * (len(us) - 1))],
            "us_max": max(us),
        }
        if data["err"]:
            entry["rmse_m"] = (sum(e * e for e in data["err"]) / len(data["err"])) ** 0.5
        out[tag] = entry
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--memory", default=os.path.join(RESULTS, "memory_usage.csv"))
    ap.add_argument("--bench", default=os.path.join(RESULTS, "inference_bench.csv"))
    ap.add_argument("--flight", default=None,
                    help="default: the most recent results/flight_*.csv")
    ap.add_argument("--out", default=os.path.join(RESULTS, "summary.csv"))
    args = ap.parse_args()

    flight_path = args.flight
    if flight_path is None:
        candidates = sorted(glob.glob(os.path.join(RESULTS, "flight_*.csv")))
        flight_path = candidates[-1] if candidates else None

    memory = {r["tag"]: r for r in read_csv(args.memory)}
    bench = {r["tag"]: r for r in read_csv(args.bench)}
    flight = aggregate_flight(read_csv(flight_path))

    if flight_path:
        print("flight data: %s" % os.path.basename(flight_path))

    rows = []
    for variant in MEASURED_VARIANTS:
        m = memory.get(variant.tag, {})
        b = bench.get(variant.tag, {})
        f = flight.get(variant.tag, {})
        flash_b = to_float(m.get("d_flash"), 0)
        ram_b = to_float(m.get("d_ram"), 0)
        bench_us = to_float(b.get("us_mean"), 0)
        rows.append({
            "tag": variant.tag,
            "label": variant.label,
            "arch": m.get("arch", ""),
            "n_params": m.get("n_params", ""),
            "weight_kib": round(to_float(m.get("weight_bytes"), 0) / 1024.0, 2),
            "code_bytes": m.get("code_bytes", ""),
            "flash_bytes": m.get("d_flash", ""),
            "flash_pct": round(100.0 * flash_b / FLASH_BUDGET, 3),
            "ram_bytes": m.get("d_ram", ""),
            "ram_pct": round(100.0 * ram_b / RAM_BUDGET, 3),
            "bench_us_min": b.get("us_min", ""),
            "bench_us_mean": b.get("us_mean", ""),
            "bench_us_max": b.get("us_max", ""),
            "bench_us_guide": b.get("us_guide", ""),
            "bench_us_nn": b.get("us_nn", ""),
            # Share of one 1 kHz stabilizer tick (where it runs) and of the
            # 60 Hz control period (how often it runs).
            "cpu_pct_tick": round(100.0 * bench_us / TICK_US, 2) if bench_us else "",
            "cpu_pct_period": round(100.0 * bench_us / PERIOD_US, 3) if bench_us else "",
            "flight_us_mean": round(f["us_mean"], 2) if f else "",
            "flight_us_p95": round(f["us_p95"], 2) if f else "",
            "flight_rmse_m": round(f["rmse_m"], 4) if f.get("rmse_m") else "",
            "flight_samples": f.get("n", ""),
        })

    os.makedirs(RESULTS, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\nBudgets: flash %d B (1008 KiB), RAM %d B (128 KiB), "
          "one stabilizer tick %.0f us, one 60 Hz period %.0f us"
          % (FLASH_BUDGET, RAM_BUDGET, TICK_US, PERIOD_US))
    print("Flash/RAM are the *marginal* cost over an image with the stock PID only.\n")

    print("%-20s %-9s %8s %10s %7s %8s %6s %11s %7s"
          % ("controller", "arch", "params", "flash B", "flash%", "ram B",
             "ram%", "t_inf [us]", "tick%"))
    print("-" * 96)
    for r in rows:
        bench_us = to_float(r["bench_us_mean"])
        print("%-20s %-9s %8s %10s %6.3f%% %8s %5.3f%% %11s %6s"
              % (r["label"], r["arch"] or "-", r["n_params"], r["flash_bytes"],
                 r["flash_pct"], r["ram_bytes"], r["ram_pct"],
                 ("%.1f" % bench_us) if bench_us else "-",
                 ("%.1f%%" % r["cpu_pct_tick"]) if r["cpu_pct_tick"] else "-"))

    print("\n%% LaTeX (booktabs)")
    print(r"\begin{tabular}{llrrrrr}")
    print(r"\toprule")
    print(r"Controller & Arch. & Params & Flash & RAM & "
          r"$t_\mathrm{inf}$ [\si{\micro\second}] & CPU \\")
    print(r"\midrule")
    for r in rows:
        bench_us = to_float(r["bench_us_mean"])
        print(r"%s & %s & %s & \SI{%s}{\byte} (\SI{%.2f}{\percent}) & "
              r"\SI{%s}{\byte} (\SI{%.2f}{\percent}) & %s & \SI{%.2f}{\percent} \\" % (
                  r["label"].replace("[", "$[").replace("]", "]$"),
                  r["arch"].replace("[", "$[").replace("]", "]$") or "--",
                  r["n_params"] or "--",
                  r["flash_bytes"] or "--", r["flash_pct"],
                  r["ram_bytes"] or "--", r["ram_pct"],
                  ("%.1f" % bench_us) if bench_us else "--",
                  r["cpu_pct_period"] or 0.0,
              ))
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
