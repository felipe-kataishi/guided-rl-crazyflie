#!/usr/bin/env python3
"""Measure inference time on the Crazyflie without flying.

Two modes, both leaving the motors on the stock PID:

``dry`` (default)
    Sets ``pag.dry = 1`` and lets the controller run the selected policy at
    60 Hz *inside the stabilizer task*, discarding the result.  This is the
    number to quote: it is measured in the loop that will actually run it,
    paced exactly as it will be in flight, and it cannot destabilise anything
    because it is not a separate task competing for the CPU.

``app``
    The free-running loop in pag_bench.c.  Many more samples per second, but it
    runs in the app task and therefore has to tiptoe around the watchdog and
    the stabilizer rate supervisor.  Use it for a second opinion.

Run this before any flight -- it costs nothing if it goes wrong, and it proves
the firmware was flashed with the variants you think it was.

Writes results/inference_bench.csv.

Usage
-----
    python3 bench_onboard.py --uri radio://0/80/2M/E7E7E7E7E7
    python3 bench_onboard.py --variants sim_pid,pag_16_8 --seconds 8
    python3 bench_onboard.py --mode app --iters 2000
"""

import argparse
import csv
import os
import sys
import time

try:
    import cflib.crtp
    from cflib.crazyflie import Crazyflie
    from cflib.crazyflie.log import LogConfig
    from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
    CFLIB_ERROR = None
except ImportError as exc:  # keep --help working on a machine without cflib
    CFLIB_ERROR = str(exc)

HERE = os.path.dirname(os.path.abspath(__file__))
PAG_DIR = os.path.dirname(HERE)
sys.path.insert(0, PAG_DIR)
from pag_variants import MEASURED_VARIANTS, by_tag  # noqa: E402

DEFAULT_URI = "radio://0/80/2M/E7E7E7E7E7"
CPU_HZ = 168e6

#: Published by pag_bench.c (the app-task loop).
APP_VARS = [
    ("pagb.done", "uint8_t"),
    ("pagb.err", "uint8_t"),
    ("pagb.var", "uint8_t"),
    ("pagb.usMin", "float"),
    ("pagb.usMean", "float"),
    ("pagb.usMax", "float"),
]
APP_VARS2 = [
    ("pagb.n", "uint32_t"),
    ("pagb.usObs", "float"),
    ("pagb.usGde", "float"),
    ("pagb.usNn", "float"),
    # diagnostics, so a refusal or a reboot says what happened
    ("pagb.prog", "uint16_t"),
    ("sys.isFlying", "uint8_t"),
]

#: Published by pag_controller.c, used by the dry-run mode.
DRY_VARS = [
    ("pag.usMin", "float"),
    ("pag.usAvg", "float"),
    ("pag.usMax", "float"),
    ("pag.nTick", "uint32_t"),
    ("pag.hz", "uint16_t"),
    ("pag.ctrl", "uint8_t"),
    ("pag.stat", "uint8_t"),
]
DRY_VARS2 = [
    ("pag.cycObs", "uint32_t"),
    ("pag.cycGde", "uint32_t"),
    ("pag.cycNn", "uint32_t"),
    ("pag.cycTot", "uint32_t"),
]

ERRORS = {
    0: "ok",
    1: "refused: the drone is flying",
    2: "variant not compiled into this image",
    3: "refused: a policy is selected (pag.ctrl != 0)",
    4: "the DWT cycle counter is not running",
}

CSV_FIELDS = ["id", "tag", "label", "mode", "samples", "us_min", "us_mean",
              "us_max", "us_obs", "us_guide", "us_nn", "policy_hz",
              "pct_of_60hz_budget", "error"]


class Reader(object):
    """Latest value of every subscribed log variable, plus per-stage averages."""

    def __init__(self, scf, groups, period_ms=20):
        self.latest = {}
        self.configs = []
        self.accum = {}
        self.accum_n = 0
        self.accum_keys = ()
        for i, group in enumerate(groups):
            cfg = LogConfig(name="pagbench%d" % i, period_in_ms=period_ms)
            for name, fmt in group:
                cfg.add_variable(name, fmt)
            scf.cf.log.add_config(cfg)
            cfg.data_received_cb.add_callback(self._on_data)
            cfg.start()
            self.configs.append(cfg)

    def _on_data(self, timestamp, data, logconf):
        self.latest.update(data)
        if self.accum_keys and all(k in data for k in self.accum_keys):
            for k in self.accum_keys:
                self.accum[k] = self.accum.get(k, 0) + data[k]
            self.accum_n += 1

    def collect(self, keys):
        """Start averaging `keys` over every packet from here on."""
        self.accum_keys = tuple(keys)
        self.accum = {}
        self.accum_n = 0

    def averages(self):
        if not self.accum_n:
            return {}
        return {k: v / float(self.accum_n) for k, v in self.accum.items()}

    def stop(self):
        for cfg in self.configs:
            try:
                cfg.stop()
            except Exception:  # noqa: BLE001 - nothing useful to do on teardown
                pass

    def wait_for(self, key, predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if key in self.latest and predicate(self.latest[key]):
                return True
            time.sleep(0.05)
        return False


def run_dry(scf, variants, seconds):
    """Time each controller at 60 Hz inside the stabilizer loop."""
    reader = Reader(scf, (DRY_VARS, DRY_VARS2))
    time.sleep(0.5)
    rows = []

    scf.cf.param.set_value("pag.ctrl", 0)
    scf.cf.param.set_value("pag.dry", 1)
    time.sleep(0.3)

    stage_keys = ("pag.cycObs", "pag.cycGde", "pag.cycNn")
    try:
        for variant in variants:
            print("  %-12s ..." % variant.tag, end="", flush=True)
            scf.cf.param.set_value("pag.ctrl", variant.id)
            time.sleep(0.6)           # let the switch settle
            # Reset *after* settling, so the window does not include the first
            # few ticks that still run out of cold flash.
            scf.cf.param.set_value("pag.rstStats", 1)
            time.sleep(0.1)
            reader.collect(stage_keys)

            time.sleep(seconds)

            lat = dict(reader.latest)
            avg = reader.averages()
            scf.cf.param.set_value("pag.ctrl", 0)
            time.sleep(0.3)

            ticks = int(lat.get("pag.nTick", 0))
            if ticks == 0:
                print(" FAILED (no policy ticks -- is pag.dry supported?)")
                rows.append({"id": variant.id, "tag": variant.tag,
                             "label": variant.label, "mode": "dry",
                             "error": "no ticks"})
                continue

            us = 1e6 / CPU_HZ
            row = {
                "id": variant.id, "tag": variant.tag, "label": variant.label,
                "mode": "dry", "samples": ticks,
                "us_min": lat.get("pag.usMin"),
                "us_mean": lat.get("pag.usAvg"),
                "us_max": lat.get("pag.usMax"),
                "us_obs": avg.get("pag.cycObs", 0) * us,
                "us_guide": avg.get("pag.cycGde", 0) * us,
                "us_nn": avg.get("pag.cycNn", 0) * us,
                "policy_hz": lat.get("pag.hz"),
                "error": "",
            }
            row["pct_of_60hz_budget"] = 100.0 * row["us_mean"] / (1e6 / 60.0)
            rows.append(row)
            print(" min %7.2f  mean %7.2f  max %7.2f us   (obs %.2f / guide %.2f"
                  " / nn %.2f)  %d ticks @ %s Hz"
                  % (row["us_min"], row["us_mean"], row["us_max"], row["us_obs"],
                     row["us_guide"], row["us_nn"], ticks, row["policy_hz"]))
    finally:
        scf.cf.param.set_value("pag.ctrl", 0)
        scf.cf.param.set_value("pag.dry", 0)
        reader.stop()
    return rows


def run_app(scf, variants, iters):
    """Time each controller in the free-running app-task loop."""
    reader = Reader(scf, (APP_VARS, APP_VARS2), period_ms=50)
    time.sleep(0.5)
    rows = []

    scf.cf.param.set_value("pag.ctrl", 0)
    scf.cf.param.set_value("pag.dry", 0)
    scf.cf.param.set_value("pagb.iters", iters)
    time.sleep(0.3)

    try:
        for variant in variants:
            print("  %-12s ..." % variant.tag, end="", flush=True)
            reader.latest.pop("pagb.done", None)
            scf.cf.param.set_value("pagb.run", variant.id + 1)

            # compute plus the 5 ms it steps aside every 8 iterations
            timeout = 15.0 + iters * 0.01
            if not reader.wait_for("pagb.done", lambda v: v == 1, timeout):
                err = int(reader.latest.get("pagb.err", -1))
                reason = ERRORS.get(err, "timeout (no response)")
                print(" FAILED (%s)" % reason)
                print("        reached iteration %s of %d; sys.isFlying=%s"
                      % (reader.latest.get("pagb.prog"), iters,
                         reader.latest.get("sys.isFlying")))
                rows.append({"id": variant.id, "tag": variant.tag,
                             "label": variant.label, "mode": "app",
                             "error": reason})
                continue

            time.sleep(0.2)  # let the second block catch up
            lat = reader.latest
            if int(lat.get("pagb.var", -1)) != variant.id:
                print(" FAILED (variant mismatch)")
                continue

            row = {
                "id": variant.id, "tag": variant.tag, "label": variant.label,
                "mode": "app", "samples": int(lat.get("pagb.n", 0)),
                "us_min": lat.get("pagb.usMin"),
                "us_mean": lat.get("pagb.usMean"),
                "us_max": lat.get("pagb.usMax"),
                "us_obs": lat.get("pagb.usObs"),
                "us_guide": lat.get("pagb.usGde"),
                "us_nn": lat.get("pagb.usNn"),
                "policy_hz": "",
                "error": "",
            }
            row["pct_of_60hz_budget"] = 100.0 * row["us_mean"] / (1e6 / 60.0)
            rows.append(row)
            print(" min %7.2f  mean %7.2f  max %7.2f us   (obs %.2f / guide %.2f"
                  " / nn %.2f)  %d samples"
                  % (row["us_min"], row["us_mean"], row["us_max"], row["us_obs"],
                     row["us_guide"], row["us_nn"], row["samples"]))
    finally:
        reader.stop()
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uri", default=os.environ.get("CF_URI", DEFAULT_URI))
    ap.add_argument("--mode", choices=("dry", "app"), default="dry")
    ap.add_argument("--seconds", type=float, default=6.0,
                    help="dry mode: seconds per controller (60 ticks/s)")
    ap.add_argument("--iters", type=int, default=2000,
                    help="app mode: iterations per controller")
    ap.add_argument("--variants", default=None,
                    help="comma separated tags; default is all measured variants")
    ap.add_argument("--out", default=os.path.join(PAG_DIR, "results",
                                                  "inference_bench.csv"))
    args = ap.parse_args()

    if CFLIB_ERROR is not None:
        sys.exit("cflib is required:  pip install cflib  (%s)" % CFLIB_ERROR)

    variants = MEASURED_VARIANTS
    if args.variants:
        variants = [by_tag(t.strip()) for t in args.variants.split(",")]

    cflib.crtp.init_drivers()
    with SyncCrazyflie(args.uri, cf=Crazyflie(rw_cache=os.path.join(HERE, "cache"))) as scf:
        build = int(scf.cf.param.get_value("pag.build"))
        print("connected; firmware build variant = %d, mode = %s"
              % (build, args.mode))
        if build >= 0:
            print("  note: this image only contains variant %d" % build)
            variants = [v for v in variants if v.id == build]

        if args.mode == "dry":
            rows = run_dry(scf, variants, args.seconds)
        else:
            rows = run_app(scf, variants, args.iters)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})
    print("\nwrote %s" % args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
