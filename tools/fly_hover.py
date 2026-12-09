#!/usr/bin/env python3
"""Hover test: take off on the stock PID, switch controller, log to CSV.

Flow
----
    reset + converge the estimator  ->  arm  ->  high-level takeoff (stock PID)
    ->  settle  ->  for each requested variant:
            switch pag.ctrl, hover, switch back to the stock PID, settle
    ->  land  ->  disarm

Everything the firmware publishes (per-tick cycle counts, the final rotor
commands, the estimated and desired pose) is written to one CSV with a
``variant`` column so the segments can be separated afterwards.

The script lands immediately if the firmware reports that it fell back to the
stock PID, and on Ctrl-C.

Safety
------
Fly in a cage or over a net, with an arm's length between you and the drone.
Start with ``--variants sim_pid`` (the PID guide alone): if the sim-to-real
mapping is off, that is the variant that will show it most clearly, and it has
no learned component that could do something surprising.

Usage
-----
    python3 fly_hover.py --uri radio://0/80/2M/E7E7E7E7E7 --variants sim_pid
    python3 fly_hover.py --variants sim_pid,pag_16_8,pag_16_16 --hover 8
"""

import argparse
import csv
import datetime
import math
import os
import sys
import threading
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

#: ControllerTypeOot in controller.h (AutoSelect, PID, Mellinger, INDI,
#: Brescianini, Lee, Oot).  CONFIG_CONTROLLER_OOT already forces it at boot.
CONTROLLER_TYPE_OOT = 6

#: Status bits published by pag_controller.c
ST_POLICY_ACTIVE = 0x01
ST_FB_NONFINITE = 0x02
ST_FB_SETPOINT = 0x04
ST_SWITCH_REJECTED = 0x08
ST_TICK_OVERRUN = 0x10

LOG_BLOCKS = {
    "tim": [("pag.cycTot", "uint32_t"), ("pag.cycObs", "uint32_t"),
            ("pag.cycGde", "uint32_t"), ("pag.cycNn", "uint32_t"),
            ("pag.ctrl", "uint8_t"), ("pag.stat", "uint8_t"),
            ("pag.cvChk", "uint8_t"), ("pag.hz", "uint16_t")],
    "pos": [("stateEstimate.x", "float"), ("stateEstimate.y", "float"),
            ("stateEstimate.z", "float"), ("stateEstimate.roll", "float"),
            ("stateEstimate.pitch", "float"), ("stateEstimate.yaw", "float")],
    "act": [("pag.a0", "float"), ("pag.a1", "float"), ("pag.a2", "float"),
            ("pag.a3", "float"), ("pag.thrSi", "float")],
    # The guide's action before the network correction. a - g is what the
    # network actually contributed, which is the thing to look at when a PAG
    # variant behaves differently from the guide alone.
    "gde": [("pag.g0", "float"), ("pag.g1", "float"), ("pag.g2", "float"),
            ("pag.g3", "float")],
    "tgt": [("ctrltarget.x", "float"), ("ctrltarget.y", "float"),
            ("ctrltarget.z", "float"), ("pag.usAvg", "float"),
            ("pag.usMax", "float"), ("pag.thrEst", "float")],
    # Applied PWM, so the thrust the motors are really producing can be
    # reconstructed and compared against what the policy asked for.
    "mot": [("motor.m1", "uint16_t"), ("motor.m2", "uint16_t"),
            ("motor.m3", "uint16_t"), ("motor.m4", "uint16_t"),
            ("pm.vbat", "float")],
}

CSV_FIELDS = [
    "t", "variant_id", "variant_tag", "mode",
    "pag_ctrl", "pag_stat", "pag_cvchk", "pag_hz", "thr_est", "mass_est",
    "cyc_tot", "cyc_obs", "cyc_guide", "cyc_nn",
    "us_tot", "us_obs", "us_guide", "us_nn", "us_avg", "us_max",
    "x", "y", "z", "roll", "pitch", "yaw",
    "target_x", "target_y", "target_z",
    "a0", "a1", "a2", "a3", "thrust_si",
    "g0", "g1", "g2", "g3", "n0", "n1", "n2", "n3",
    "m1", "m2", "m3", "m4", "vbat", "thrust_actual",
]

#: power_distribution_quadrotor.c: thrust [N] per rotor for a PWM ratio in
#: [0,1], at the nominal supply voltage.
PWM_TO_THRUST_A = 0.091492681
PWM_TO_THRUST_B = 0.067673604

#: motors.c:motorsCompensateBatteryVoltage() -- volts needed for a given thrust
#: on its internal 0..60 scale.
BAT_COMP_A = -0.0006239
BAT_COMP_B = 0.088

#: cf2x.urdf
MASS_SIM = 0.027
G = 9.81

#: PIDController.py P_COEFF_FOR[2]; used to project the policy's commanded
#: thrust back to what it would be at zero altitude error.
P_COEFF_FOR_Z = 1.0


def pwm_to_thrust(pwm_ratio):
    p = max(0.0, min(1.0, pwm_ratio))
    return PWM_TO_THRUST_A * p * p + PWM_TO_THRUST_B * p


def uncompensate_battery(pwm_ratio, vbat):
    """Undo motorsCompensateBatteryVoltage().

    `motor.m1..m4` log the PWM actually applied, which the firmware has already
    boosted to compensate for the supply voltage.  Feeding that straight into
    pwmToThrust -- a nominal-voltage model -- overestimates the thrust badly:
    at 3.46 V it reads 27 % high.  Invert the compensation first.
    """
    if not vbat or vbat < 2.0:          # the firmware skips compensation here
        return pwm_ratio
    volts = pwm_ratio * vbat
    disc = BAT_COMP_B * BAT_COMP_B + 4.0 * BAT_COMP_A * volts
    if disc <= 0.0:                     # outside the model's range
        return None
    t60 = (-BAT_COMP_B + math.sqrt(disc)) / (2.0 * BAT_COMP_A)
    return max(0.0, min(1.0, t60 / 60.0))


def actual_thrust(row):
    """Total rotor thrust implied by the applied PWM, in newtons.

    Calibration-dependent on two stacked models, so treat it as a diagnostic.
    For a steady hover the trustworthy figure is simply m*g.
    """
    total = 0.0
    vbat = row.get("vbat")
    for key in ("m1", "m2", "m3", "m4"):
        value = row.get(key)
        if value is None:
            return None
        p = uncompensate_battery(value / 65535.0, vbat)
        if p is None:
            return None
        total += pwm_to_thrust(p)
    return total


class Recorder(object):
    """Latest-value cache; one CSV row is emitted per timing-block packet."""

    def __init__(self, scf, period_ms):
        self.lock = threading.Lock()
        self.latest = {}
        self.rows = []
        self.t0 = None
        self.variant = (None, "", "")
        self.recording = False
        self.fault = None
        self.configs = []

        for name, variables in LOG_BLOCKS.items():
            cfg = LogConfig(name=name, period_in_ms=period_ms)
            for var, fmt in variables:
                cfg.add_variable(var, fmt)
            scf.cf.log.add_config(cfg)
            if name == "tim":
                cfg.data_received_cb.add_callback(self._on_timing)
            else:
                cfg.data_received_cb.add_callback(self._on_other)
            cfg.start()
            self.configs.append(cfg)

    def _on_other(self, timestamp, data, logconf):
        with self.lock:
            self.latest.update(data)

    def _on_timing(self, timestamp, data, logconf):
        with self.lock:
            self.latest.update(data)
            stat = int(data.get("pag.stat", 0))
            if stat & (ST_FB_NONFINITE | ST_FB_SETPOINT) and self.fault is None:
                self.fault = stat
            if not self.recording:
                return
            if self.t0 is None:
                self.t0 = timestamp
            g = self.latest.get
            vid, vtag, vmode = self.variant
            row = {
                "t": (timestamp - self.t0) / 1000.0,
                "variant_id": vid, "variant_tag": vtag, "mode": vmode,
                "pag_ctrl": g("pag.ctrl"), "pag_stat": stat,
                "pag_cvchk": g("pag.cvChk"), "pag_hz": g("pag.hz"),
                "thr_est": g("pag.thrEst"),
                "mass_est": (MASS_SIM * g("pag.thrEst")
                             if g("pag.thrEst") is not None else None),
                "cyc_tot": g("pag.cycTot"), "cyc_obs": g("pag.cycObs"),
                "cyc_guide": g("pag.cycGde"), "cyc_nn": g("pag.cycNn"),
                "us_tot": 1e6 * g("pag.cycTot", 0) / CPU_HZ,
                "us_obs": 1e6 * g("pag.cycObs", 0) / CPU_HZ,
                "us_guide": 1e6 * g("pag.cycGde", 0) / CPU_HZ,
                "us_nn": 1e6 * g("pag.cycNn", 0) / CPU_HZ,
                "us_avg": g("pag.usAvg"), "us_max": g("pag.usMax"),
                "x": g("stateEstimate.x"), "y": g("stateEstimate.y"),
                "z": g("stateEstimate.z"), "roll": g("stateEstimate.roll"),
                "pitch": g("stateEstimate.pitch"), "yaw": g("stateEstimate.yaw"),
                "target_x": g("ctrltarget.x"), "target_y": g("ctrltarget.y"),
                "target_z": g("ctrltarget.z"),
                "a0": g("pag.a0"), "a1": g("pag.a1"),
                "a2": g("pag.a2"), "a3": g("pag.a3"),
                "thrust_si": g("pag.thrSi"),
                "g0": g("pag.g0"), "g1": g("pag.g1"),
                "g2": g("pag.g2"), "g3": g("pag.g3"),
                "m1": g("motor.m1"), "m2": g("motor.m2"),
                "m3": g("motor.m3"), "m4": g("motor.m4"),
                "vbat": g("pm.vbat"),
            }
            row["thrust_actual"] = actual_thrust(row)
            for i in range(4):   # the network's own contribution
                a, gd = row.get("a%d" % i), row.get("g%d" % i)
                row["n%d" % i] = (a - gd) if (a is not None and gd is not None) else None
            self.rows.append(row)

    def set_variant(self, vid, tag, mode=""):
        with self.lock:
            self.variant = (vid, tag, mode)

    def start(self):
        self.recording = True

    def stop(self):
        self.recording = False
        for cfg in self.configs:
            try:
                cfg.stop()
            except Exception:  # noqa: BLE001 - nothing useful to do on teardown
                pass


def reset_estimator(scf, timeout=20.0):
    """Restart the Kalman filter and wait for the position variance to settle."""
    scf.cf.param.set_value("kalman.resetEstimation", 1)
    time.sleep(0.2)
    scf.cf.param.set_value("kalman.resetEstimation", 0)

    cfg = LogConfig(name="var", period_in_ms=100)
    for axis in ("varPX", "varPY", "varPZ"):
        cfg.add_variable("kalman." + axis, "float")

    history = {"varPX": [], "varPY": [], "varPZ": []}
    done = threading.Event()
    threshold = 0.001

    def on_data(timestamp, data, logconf):
        converged = True
        for axis in history:
            history[axis].append(data["kalman." + axis])
            history[axis] = history[axis][-10:]
            if len(history[axis]) < 10:
                converged = False
            elif max(history[axis]) - min(history[axis]) > threshold:
                converged = False
        if converged:
            done.set()

    scf.cf.log.add_config(cfg)
    cfg.data_received_cb.add_callback(on_data)
    cfg.start()
    ok = done.wait(timeout)
    cfg.stop()
    if not ok:
        raise RuntimeError("the position estimate did not converge -- is the "
                           "Lighthouse geometry loaded and the deck in view?")


def land_now(scf, height=0.0, duration=2.0):
    try:
        scf.cf.param.set_value("pag.ctrl", 0)
        time.sleep(0.1)
        scf.cf.high_level_commander.land(height, duration)
        time.sleep(duration + 0.6)
        scf.cf.high_level_commander.stop()
    finally:
        try:
            scf.cf.platform.send_arming_request(False)
        except Exception:  # noqa: BLE001 - older cflib without arming support
            pass


def run(args, variants, state):
    """`state` is a mutable dict owned by the caller, so the samples collected
    so far survive any exception raised in here -- which is exactly the moment
    the log is most wanted."""
    cflib.crtp.init_drivers()

    with SyncCrazyflie(args.uri, cf=Crazyflie(rw_cache=os.path.join(HERE, "cache"))) as scf:
        build = int(scf.cf.param.get_value("pag.build"))
        print("connected; firmware build variant = %d" % build)
        if build >= 0:
            variants = [v for v in variants if v.id == build]
            if not variants:
                raise SystemExit("this image only contains variant %d" % build)

        scf.cf.param.set_value("pag.ctrl", 0)
        scf.cf.param.set_value("pag.dry", 2 if args.shadow else 0)
        scf.cf.param.set_value("pag.keepPid", 1 if args.keep_pid else 0)
        scf.cf.param.set_value("pag.rateSrc", args.rate_src)
        scf.cf.param.set_value("pag.thrScale", args.thr_scale)
        scf.cf.param.set_value("pag.torScale", args.tor_scale)
        scf.cf.param.set_value("pag.phiScale", args.phi_scale)
        scf.cf.param.set_value("pag.adapt", 1 if args.adapt else 0)
        scf.cf.param.set_value("pag.adaptK", args.adapt_k)
        time.sleep(0.3)
        print("mass %.3f kg -> collective scale %.3f, torque scale %.3f, "
              "adapt %s, phiScale %.2f"
              % (args.mass, args.thr_scale, args.tor_scale,
                 "on" if args.adapt else "off", args.phi_scale))
        # CONFIG_CONTROLLER_OOT forces ControllerTypeOot (6) at boot, so this is
        # a check rather than a setting.
        active = int(scf.cf.param.get_value("stabilizer.controller"))
        if active != CONTROLLER_TYPE_OOT:
            print("stabilizer.controller is %d, switching to the out-of-tree "
                  "controller (%d)" % (active, CONTROLLER_TYPE_OOT))
            scf.cf.param.set_value("stabilizer.controller", CONTROLLER_TYPE_OOT)
            time.sleep(0.5)
            active = int(scf.cf.param.get_value("stabilizer.controller"))
            if active != CONTROLLER_TYPE_OOT:
                raise SystemExit("could not select the out-of-tree controller -- "
                                 "is this the PAG firmware?")

        print("resetting the estimator ...")
        reset_estimator(scf)
        print("estimate converged")

        recorder = Recorder(scf, args.period_ms)
        state["recorder"] = recorder
        # Record from here, i.e. including the takeoff.  If anything goes wrong
        # before the first switch the log will say so.
        recorder.set_variant(0, "cf_pid", "stock")
        recorder.start()
        time.sleep(1.0)

        pre = dict(recorder.latest)
        print("pre-flight: x=%.3f y=%.3f z=%.3f  roll=%.1f pitch=%.1f yaw=%.1f deg"
              % (pre.get("stateEstimate.x", float("nan")),
                 pre.get("stateEstimate.y", float("nan")),
                 pre.get("stateEstimate.z", float("nan")),
                 pre.get("stateEstimate.roll", float("nan")),
                 pre.get("stateEstimate.pitch", float("nan")),
                 pre.get("stateEstimate.yaw", float("nan"))))
        yaw = pre.get("stateEstimate.yaw")
        if yaw is not None and abs(yaw) > 20.0:
            print("  WARNING: yaw is %.0f deg. The guide's target yaw is hard-coded"
                  " to 0, so it\n           will immediately command a large yaw"
                  " correction. Align the drone\n           with the Lighthouse x"
                  " axis before flying a policy." % yaw)

        try:
            scf.cf.platform.send_arming_request(True)
        except Exception:  # noqa: BLE001 - not every firmware/cflib needs arming
            pass
        time.sleep(0.5)

        print("takeoff to %.2f m on the stock PID" % args.height)
        scf.cf.high_level_commander.takeoff(args.height, args.takeoff_time)
        time.sleep(args.takeoff_time + args.settle)

        # The sensor-convention check needs the policy running to accumulate,
        # so give it a moment in shadow before trusting any live handover.
        if not args.shadow and variants:
            scf.cf.param.set_value("pag.dry", 2)
            scf.cf.param.set_value("pag.ctrl", variants[0].id)
            time.sleep(2.5)
            cv = int(recorder.latest.get("pag.cvChk", 0))
            scf.cf.param.set_value("pag.ctrl", 0)
            scf.cf.param.set_value("pag.dry", 0)
            time.sleep(0.3)
            if cv:
                axes = [n for b, n in ((1, "roll"), (2, "pitch"), (4, "yaw")) if cv & b]
                land_now(scf, 0.0, args.land_time)
                recorder.stop()
                raise SystemExit(
                    "pag.cvChk = 0x%02X: the gyro rate and the differentiated "
                    "attitude disagree in sign on %s.\nThe state_t -> simulator "
                    "mapping in pag_controller.c is wrong for that axis; it "
                    "would diverge\nthe moment it is given the motors. Refusing "
                    "to hand over." % (cv, ", ".join(axes)))
            print("sensor-convention check passed (pag.cvChk = 0)")

        mode = "shadow" if args.shadow else "live"
        for variant in variants:
            if recorder.fault:
                break
            print("  -> %s (id %d) %s for %.1f s"
                  % (variant.tag, variant.id, mode, args.hover))
            scf.cf.param.set_value("pag.rstStats", 1)
            recorder.set_variant(variant.id, variant.tag, mode)
            scf.cf.param.set_value("pag.ctrl", variant.id)

            deadline = time.time() + args.hover
            while time.time() < deadline:
                if recorder.fault:
                    break
                time.sleep(0.1)

            readback = int(scf.cf.param.get_value("pag.active"))
            expected = 0 if args.shadow else variant.id
            if readback != expected and not recorder.fault:
                print("     WARNING: firmware reports controller %d, expected %d"
                      % (readback, expected))

            scf.cf.param.set_value("pag.ctrl", 0)
            recorder.set_variant(0, "cf_pid", "stock")
            time.sleep(args.settle)

            if recorder.fault:
                print("     FELL BACK to the stock PID (pag.stat = 0x%02X)"
                      % recorder.fault)
                break

        print("landing")
        land_now(scf, 0.0, args.land_time)
        recorder.stop()


def report(rows, shadow, mass, thr_scale):
    """Per-segment timing and tracking error, plus the thrust analysis."""
    by_variant = {}
    for row in rows:
        by_variant.setdefault((row["variant_tag"], row["mode"]), []).append(row)

    print("\n%-12s %-7s %7s %9s %9s %9s"
          % ("variant", "mode", "n", "mean us", "max us", "rmse m"))
    print("-" * 60)
    for (tag, mode), seg in by_variant.items():
        us = [r["us_tot"] for r in seg if r.get("us_tot")]
        errs = []
        for r in seg:
            try:
                errs.append(((r["x"] - r["target_x"]) ** 2
                             + (r["y"] - r["target_y"]) ** 2
                             + (r["z"] - r["target_z"]) ** 2) ** 0.5)
            except (TypeError, KeyError):
                pass
        rmse = (sum(e * e for e in errs) / len(errs)) ** 0.5 if errs else float("nan")
        print("%-12s %-7s %7d %9.2f %9.2f %9.4f"
              % (tag, mode, len(seg),
                 sum(us) / len(us) if us else float("nan"),
                 max(us) if us else float("nan"), rmse))
        # Where the thrust-bias estimator ended up, if it was running.
        est = [r["thr_est"] for r in seg[int(0.7 * len(seg)):]
               if r.get("thr_est")]
        if est and abs(sum(est) / len(est) - 1.0) > 1e-3:
            scale = sum(est) / len(est)
            print("             thrust scale converged to %.3f "
                  "-> implied mass %.1f g" % (scale, 1000 * MASS_SIM * scale))
    if shadow:
        print("  NOTE: in shadow mode the stock PID is flying, so rmse is *its*\n"
              "        tracking error, not the policy's. Only the timing columns\n"
              "        describe the policy.")

    if not shadow:
        return

    for (tag, mode), seg in by_variant.items():
        if mode != "shadow":
            continue
        # Only the steady part: a hover is the one condition in which the
        # applied thrust is known exactly, because it must equal m*g.
        steady = [r for r in seg
                  if r.get("z") is not None and r.get("target_z") is not None
                  and abs(r["z"] - r["target_z"]) < 0.05]
        steady = steady[int(0.4 * len(steady)):]
        if len(steady) < 20:
            print("\n%s: not enough steady-hover samples to analyse thrust" % tag)
            continue

        def mean(key):
            vals = [r[key] for r in steady if r.get(key) is not None]
            return sum(vals) / len(vals) if vals else None

        e_z = mean("target_z") - mean("z")
        raw = mean("thrust_si") / thr_scale      # before pag.thrScale
        feedforward = raw - P_COEFF_FOR_Z * e_z  # what it would ask at e_z = 0
        needed = mass * G
        implied = mean("thrust_actual")

        print("\n%s -- thrust analysis over %d steady-hover samples "
              "(mean e_z = %+.4f m)\n" % (tag, len(steady), e_z))
        print("  policy commanded, pre-scale        %8.4f N" % raw)
        print("  ... at zero altitude error         %8.4f N   <- its gravity"
              " feedforward" % feedforward)
        print("  needed to hover %.3f kg            %8.4f N   <- physics, no"
              " calibration" % (mass, needed))
        if implied:
            print("  implied by the applied PWM         %8.4f N   <- via"
                  " pwmToThrust, diagnostic only" % implied)
        print()
        print("  scale from mass                    %8.3f" % (mass / MASS_SIM))
        if implied:
            model = needed / implied
            print("  motors vs the pwmToThrust model    %8.3f   (1.0 would mean"
                  " the model is exact)" % model)
            print("  --thr-scale including that         %8.3f"
                  % ((mass / MASS_SIM) / model))
        print("\n  If the two scales disagree, trust neither blindly: fly with"
              " --adapt and\n  read pag.thrEst, then use that number fixed for"
              " the measurement runs.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uri", default=os.environ.get("CF_URI", DEFAULT_URI))
    ap.add_argument("--variants", default="sim_pid",
                    help="comma separated tags, flown in order")
    ap.add_argument("--all", action="store_true",
                    help="fly every measured variant in one go")
    ap.add_argument("--height", type=float, default=0.8, help="hover height [m]")
    ap.add_argument("--hover", type=float, default=8.0,
                    help="seconds on each test controller")
    ap.add_argument("--settle", type=float, default=3.0,
                    help="seconds on the stock PID between controllers")
    ap.add_argument("--takeoff-time", type=float, default=3.0)
    ap.add_argument("--land-time", type=float, default=3.0)
    ap.add_argument("--period-ms", type=int, default=20, help="log period")
    ap.add_argument("--shadow", action="store_true",
                    help="run the policy alongside the stock PID without ever "
                         "giving it the motors, and report the thrust ratio. Do "
                         "this before the first live handover of any variant.")
    ap.add_argument("--rate-src", type=int, choices=(0, 1), default=1,
                    help="guide attitude-rate source: 0 differentiate the "
                         "attitude (as trained, noisy on hardware), 1 gyro")
    ap.add_argument("--mass", type=float, default=0.031,
                    help="measured airframe mass [kg], battery and decks "
                         "included (default 0.031 = CF2.1 + Lighthouse deck). "
                         "The collective scale is mass / 0.027.")
    ap.add_argument("--thr-scale", type=float, default=None,
                    help="override the collective scale directly instead of "
                         "deriving it from --mass")
    ap.add_argument("--phi-scale", type=float, default=1.0,
                    help="scale on the network correction (1.0 = the policy as "
                         "trained). Ramp 0.25 -> 0.5 -> 1.0 to find where the "
                         "learned correction stops transferring.")
    ap.add_argument("--tor-scale", type=float, default=1.0,
                    help="torque scale, J_real/J_sim (default 1.0)")
    ap.add_argument("--adapt", action="store_true",
                    help="enable the onboard thrust-bias estimator. Absorbs "
                         "residual thrust errors, but it is an adaptive loop "
                         "outside the policy -- leave it off for measurement "
                         "runs and quote a fixed --mass instead.")
    ap.add_argument("--adapt-k", type=float, default=1.0,
                    help="thrust-bias adaptation gain [scale/(m s)]")
    ap.add_argument("--no-keep-pid", dest="keep_pid", action="store_false",
                    default=True,
                    help="do not keep the stock PID converged while a policy "
                         "flies; the fallback then costs one re-init and a "
                         "brief thrust dip")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if CFLIB_ERROR is not None:
        sys.exit("cflib is required:  pip install cflib  (%s)" % CFLIB_ERROR)

    # cf2x.urdf models a 27 g airframe; the policies command the thrust that
    # hovers *that* drone, so the collective has to be scaled by the ratio.
    if args.thr_scale is None:
        args.thr_scale = args.mass / 0.027

    variants = MEASURED_VARIANTS if args.all else \
        [by_tag(t.strip()) for t in args.variants.split(",")]

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = args.out or os.path.join(PAG_DIR, "results", "flight_%s.csv" % stamp)

    # Owned here, not by run(), so a crash in there still leaves us the log.
    state = {"recorder": None}
    try:
        run(args, variants, state)
    except KeyboardInterrupt:
        print("\ninterrupted")
    except Exception as exc:  # noqa: BLE001 - we still want the samples
        print("\nrun failed: %s: %s" % (type(exc).__name__, exc))
    finally:
        recorder = state["recorder"]
        if recorder is not None and recorder.rows:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                w.writeheader()
                w.writerows(recorder.rows)
            print("wrote %d rows to %s" % (len(recorder.rows), out))
            report(recorder.rows, args.shadow, args.mass, args.thr_scale)
        else:
            print("no samples were recorded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
