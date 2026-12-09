#!/usr/bin/env python3
"""Diff the firmware's C controller against the training code.

Compiles the *same* translation units that are flashed onto the Crazyflie into
a host shared library, drives them with a scripted state trajectory, and
compares every intermediate against a Python reference:

    observation   transcription of BaseRLAviary._computeObs (KIN_V2) +
                  WaypointTrackingAviary._clipAndNormalizeState
    guide         the real PIDControl class from the repository, imported
                  without pulling in gymnasium
    network       the actor weights read straight out of best_model.zip
    action        clip(guide + phi * network, -1, 1)

An export bug, a transposed weight matrix, a missing output tanh, a sign error
in the mixer -- all of them show up here rather than on the first flight.

Usage
-----
    python3 verify_c_vs_python.py [--steps 500] [--variants pag_16_16,...]
"""

import argparse
import ctypes
import io
import os
import subprocess
import sys
import types
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PAG_DIR = os.path.dirname(HERE)
FW_DIR = os.path.join(PAG_DIR, "firmware")
#: The training package lives in this repository, so the verifier diffs the
#: firmware against the *actual* guide rather than against a copy of it.
TRAINING_PKG = os.path.join(PAG_DIR, "gym_pybullet_drones")

sys.path.insert(0, PAG_DIR)
from pag_variants import ACT_DIM, OBS_DIM, VARIANTS, by_tag, checkpoint_path  # noqa: E402

# --------------------------------------------------------------------------- #
# Environment constants (WaypointTrackingAviary + BaseAviary + cf2x.urdf)      #
# --------------------------------------------------------------------------- #
MASS = 0.027
G = 9.8
GRAVITY = MASS * G
KF = 3.16e-10
KM = 7.94e-12
THRUST2WEIGHT = 2.25
MAX_THRUST = THRUST2WEIGHT * GRAVITY
CTRL_FREQ = 60
CTRL_TIMESTEP = 1.0 / CTRL_FREQ

MAX_XY = 10.0
MAX_Z = 10.0
MAX_LIN_VEL = 3.0
MAX_ANG_VEL = 500.0 / 180.0 * np.pi
MAX_PITCH_ROLL = 85.0 / 180.0 * np.pi


# --------------------------------------------------------------------------- #
# Host build                                                                   #
# --------------------------------------------------------------------------- #
SOURCES = [
    os.path.join(HERE, "pag_host_api.c"),
    os.path.join(FW_DIR, "pag_policy.c"),
    os.path.join(FW_DIR, "pag_obs.c"),
    os.path.join(FW_DIR, "pag_pid.c"),
    os.path.join(FW_DIR, "pag_nn.c"),
    os.path.join(FW_DIR, "generated", "pag_weights.c"),
]


def build_host_lib(out_path):
    cmd = [
        "gcc", "-std=gnu11", "-O2", "-shared", "-fPIC",
        "-I", FW_DIR, "-I", os.path.join(FW_DIR, "generated"),
        "-DPAG_VARIANT=-1",
        "-o", out_path,
    ] + SOURCES + ["-lm"]
    subprocess.run(cmd, check=True)
    return out_path


class HostLib(object):
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        f32p = ctypes.POINTER(ctypes.c_float)
        self.lib.pag_host_reset.argtypes = [ctypes.c_int]
        self.lib.pag_host_reset.restype = ctypes.c_int
        self.lib.pag_host_set_last_rpy.argtypes = [f32p]
        self.lib.pag_host_set_rate_source.argtypes = [ctypes.c_int]
        self.lib.pag_host_step.argtypes = [f32p] * 10
        self.lib.pag_host_step.restype = ctypes.c_int
        self.lib.pag_host_model_shape.argtypes = [ctypes.c_int,
                                                  ctypes.POINTER(ctypes.c_int * 4)]
        self.lib.pag_host_model_shape.restype = ctypes.c_int

    @staticmethod
    def _p(arr):
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

    def reset(self, variant_id, rate_source=0):
        if self.lib.pag_host_reset(variant_id) != 0:
            raise RuntimeError("variant %d not built into the host library" % variant_id)
        # PIDControl.reset_replay() zeroes last_rpy; match it so the first step
        # of the guide is comparable.
        zero = np.zeros(3, dtype=np.float32)
        self.lib.pag_host_set_last_rpy(self._p(zero))
        self.lib.pag_host_set_rate_source(rate_source)

    def step(self, pos, vel, rpy, omega, tpos, tvel):
        obs = np.zeros(OBS_DIM, dtype=np.float32)
        guide = np.zeros(ACT_DIM, dtype=np.float32)
        corr = np.zeros(ACT_DIM, dtype=np.float32)
        act = np.zeros(ACT_DIM, dtype=np.float32)
        args = [np.ascontiguousarray(a, dtype=np.float32)
                for a in (pos, vel, rpy, omega, tpos, tvel)]
        rc = self.lib.pag_host_step(*([self._p(a) for a in args] +
                                      [self._p(obs), self._p(guide),
                                       self._p(corr), self._p(act)]))
        return rc, obs, guide, corr, act

    def model_shape(self, variant_id):
        buf = (ctypes.c_int * 4)()
        if self.lib.pag_host_model_shape(variant_id, ctypes.byref(buf)) != 0:
            return None
        return list(buf)


# --------------------------------------------------------------------------- #
# Python reference                                                             #
# --------------------------------------------------------------------------- #
def import_pid_control():
    """Load the guide, PIDControl, from the training package in this repo.

    The package __init__ registers gymnasium environments, so importing it the
    normal way would drag in gymnasium, stable-baselines3 and the whole
    simulation stack. The verification needs none of that -- only numpy, torch,
    scipy and pybullet -- so the two modules are loaded directly from their
    files and registered under the names PIDController.py expects. Running the
    verification therefore stays cheap enough to be a routine check.
    """
    import importlib.util

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod

    enums = load("gym_pybullet_drones.utils.enums",
                 os.path.join(TRAINING_PKG, "utils", "enums.py"))
    pkg = types.ModuleType("gym_pybullet_drones")
    utils = types.ModuleType("gym_pybullet_drones.utils")
    utils.enums = enums
    pkg.utils = utils
    sys.modules.setdefault("gym_pybullet_drones", pkg)
    sys.modules.setdefault("gym_pybullet_drones.utils", utils)
    ref = load("pag_reference_pid",
               os.path.join(TRAINING_PKG, "envs", "expert", "PIDController.py"))
    return ref.PIDControl, enums.DroneModel


class StubEnv(object):
    """Just enough of WaypointTrackingAviary for PIDControl to run."""

    def __init__(self, drone_model):
        self.GRAVITY = GRAVITY
        self.KM = KM
        self.KF = KF
        self.DRONE_MODEL = drone_model
        self.MAX_THRUST = MAX_THRUST
        self.CTRL_TIMESTEP = CTRL_TIMESTEP
        self.MAX_XY = MAX_XY
        self.MAX_Z = MAX_Z
        self.MAX_LIN_VEL = MAX_LIN_VEL
        self.MAX_ANG_VEL = MAX_ANG_VEL
        self.MAX_PITCH_ROLL = MAX_PITCH_ROLL
        self.step_counter = 1


class RefObs(object):
    """BaseRLAviary._computeObs() for ObservationType.KIN_V2."""

    def __init__(self):
        self.hist = [np.zeros(3) for _ in range(2)]

    def build(self, pos, vel, rpy, omega, tpos, tvel):
        # WaypointTrackingAviary._clipAndNormalizeState
        err_xy = np.clip(tpos[0:2] - pos[0:2], -MAX_XY, MAX_XY) / MAX_XY
        err_z = np.clip(tpos[2] - pos[2], -MAX_Z, MAX_Z) / MAX_Z
        rp = np.clip(rpy[0:2], -MAX_PITCH_ROLL, MAX_PITCH_ROLL) / MAX_PITCH_ROLL
        yaw = rpy[2] / np.pi
        v = np.clip(vel, -MAX_LIN_VEL, MAX_LIN_VEL) / MAX_LIN_VEL
        w = np.clip(omega, -MAX_ANG_VEL, MAX_ANG_VEL) / MAX_ANG_VEL
        obs12 = np.hstack([err_xy, err_z, rp, yaw, v, w])

        ret = np.hstack([obs12, self.hist[0], self.hist[1]])
        self.hist.append(ret[0:3].copy())
        self.hist = self.hist[-2:]
        # Target position/velocity: the environment clips after dividing by the
        # same constant, which never binds, so the clip is omitted.
        ret = np.hstack([ret, tpos / MAX_XY, tvel / MAX_LIN_VEL])
        return ret.astype(np.float64)


def load_mlp(checkpoint):
    import torch
    with zipfile.ZipFile(checkpoint) as z:
        sd = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu")
    return [(sd["actor.mu.%d.weight" % i].numpy().astype(np.float64),
             sd["actor.mu.%d.bias" % i].numpy().astype(np.float64))
            for i in (0, 2, 4)]


def mlp_forward(layers, x):
    h = x
    for w, b in layers:
        h = np.tanh(w @ h + b)
    return h


# --------------------------------------------------------------------------- #
# Trajectory                                                                   #
# --------------------------------------------------------------------------- #
def check_rate_source(host, variants, n_steps, tol):
    """Exercise the PAG_RATE_FROM_GYRO branch of the guide.

    There is no Python reference for it -- the training code only differentiates
    the attitude -- so instead the two branches are driven with a trajectory
    whose gyro signal is *exactly* the finite difference of its attitude. Both
    must then produce the same action, which pins down the new branch without
    inventing a second reference implementation.
    """
    dt = CTRL_TIMESTEP
    rng = np.random.RandomState(7)
    t = np.arange(n_steps) * dt

    traj = []
    prev = np.zeros(3)          # matches the seeded last_rpy of zeros
    for k in range(n_steps):
        rpy = np.array([0.15 * np.sin(2.1 * t[k]), 0.12 * np.cos(1.3 * t[k]),
                        0.20 * np.sin(0.5 * t[k])]) + 0.002 * rng.randn(3)
        omega = (rpy - prev) / dt
        prev = rpy
        pos = np.array([0.02, -0.03, 1.0])
        vel = np.array([0.05, -0.04, 0.01])
        traj.append((pos, vel, rpy, omega, np.array([0.0, 0.0, 1.0]), np.zeros(3)))

    worst = []
    for variant in variants:
        acts = {}
        for source in (0, 1):
            host.reset(variant.id, rate_source=source)
            out = []
            for (pos, vel, rpy, omega, tpos, tvel) in traj:
                _rc, _obs, _g, _c, act = host.step(pos, vel, rpy, omega, tpos, tvel)
                out.append(act.copy())
            acts[source] = np.array(out)
        err = float(np.max(np.abs(acts[0] - acts[1])))
        worst.append((variant.tag, err, err <= tol))
    return worst


def make_trajectory(n_steps, seed=0):
    """A wobbly hover: large enough excursions to exercise the clipping paths,
    small enough to stay in the region the agents were trained in."""
    rng = np.random.RandomState(seed)
    t = np.arange(n_steps) * CTRL_TIMESTEP
    traj = []
    for k in range(n_steps):
        pos = np.array([0.30 * np.sin(1.7 * t[k]), 0.25 * np.cos(2.3 * t[k]),
                        1.0 + 0.15 * np.sin(0.9 * t[k])]) + 0.01 * rng.randn(3)
        vel = np.array([0.51 * np.cos(1.7 * t[k]), -0.58 * np.sin(2.3 * t[k]),
                        0.135 * np.cos(0.9 * t[k])]) + 0.02 * rng.randn(3)
        rpy = np.array([0.20 * np.sin(2.1 * t[k]), 0.18 * np.cos(1.3 * t[k]),
                        0.35 * np.sin(0.5 * t[k])]) + 0.005 * rng.randn(3)
        omega = np.array([0.42 * np.cos(2.1 * t[k]), -0.23 * np.sin(1.3 * t[k]),
                          0.175 * np.cos(0.5 * t[k])]) + 0.02 * rng.randn(3)
        tpos = np.array([0.0, 0.0, 1.0])
        tvel = np.zeros(3)
        traj.append((pos, vel, rpy, omega, tpos, tvel))
    return traj


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--variants", default=None,
                    help="comma separated tags; default is every measured variant")
    ap.add_argument("--tol-obs", type=float, default=1e-6)
    ap.add_argument("--tol-act", type=float, default=2e-3)
    ap.add_argument("--keep-lib", action="store_true")
    args = ap.parse_args()

    lib_path = os.path.join(HERE, "libpag_host.so")
    print("building host library ...")
    build_host_lib(lib_path)
    host = HostLib(lib_path)

    PIDControl, DroneModel = import_pid_control()
    stub = StubEnv(DroneModel.CF2X)

    selected = [v for v in VARIANTS if v.kind != "cf_pid"]
    if args.variants:
        wanted = [s.strip() for s in args.variants.split(",")]
        selected = [by_tag(t) for t in wanted]

    traj = make_trajectory(args.steps)
    rows, failures = [], []

    for variant in selected:
        # Mode 0 is the one that must reproduce the training code exactly.
        host.reset(variant.id, rate_source=0)

        pid = PIDControl(stub)
        pid.shape_ = 1
        pid.reset_replay()

        ref_obs = RefObs()
        layers = None
        if variant.checkpoint:
            layers = load_mlp(checkpoint_path(variant, PAG_DIR))
            shape = host.model_shape(variant.id)
            expected = [layers[0][0].shape[1], layers[0][0].shape[0],
                        layers[1][0].shape[0], layers[2][0].shape[0]]
            if shape != expected:
                failures.append("%s: C shape %s != checkpoint %s"
                                % (variant.tag, shape, expected))

        e_obs = e_guide = e_corr = e_act = 0.0

        for (pos, vel, rpy, omega, tpos, tvel) in traj:
            rc, c_obs, c_guide, c_corr, c_act = host.step(pos, vel, rpy, omega,
                                                          tpos, tvel)
            if rc != 0:
                failures.append("%s: C returned a non-finite action" % variant.tag)
                break

            p_obs = ref_obs.build(pos, vel, rpy, omega, tpos, tvel)

            # The guide always runs on the *C* observation so that an
            # observation mismatch is reported once, not amplified through the
            # PID's integrators.
            if variant.kind == "td3":
                p_guide = np.zeros(ACT_DIM)
            else:
                p_guide = np.asarray(
                    pid.get_action(c_obs.astype(np.float64)[None, None, :])
                ).reshape(ACT_DIM)

            if layers is None:
                p_corr = np.zeros(ACT_DIM)
                p_act = p_guide
            else:
                if variant.kind == "pag":
                    x = np.concatenate([c_obs.astype(np.float64), c_guide.astype(np.float64)])
                else:
                    x = c_obs.astype(np.float64)
                p_corr = mlp_forward(layers, x)
                if variant.kind == "pag":
                    p_act = np.clip(c_guide + variant.phi * p_corr, -1.0, 1.0)
                else:
                    p_act = p_corr

            e_obs = max(e_obs, np.max(np.abs(c_obs - p_obs)))
            e_guide = max(e_guide, np.max(np.abs(c_guide - p_guide)))
            e_corr = max(e_corr, np.max(np.abs(c_corr - p_corr)))
            e_act = max(e_act, np.max(np.abs(c_act - p_act)))

        rows.append((variant.tag, variant.label, e_obs, e_guide, e_corr, e_act))
        if e_obs > args.tol_obs:
            failures.append("%s: observation error %.3e > %.0e"
                            % (variant.tag, e_obs, args.tol_obs))
        if e_act > args.tol_act:
            failures.append("%s: action error %.3e > %.0e"
                            % (variant.tag, e_act, args.tol_act))

    print("\nmax |C - Python| over %d steps, rate source = attitude "
          "(as trained)\n" % args.steps)
    print("%-12s %-20s %10s %10s %10s %10s"
          % ("tag", "label", "obs", "guide", "network", "action"))
    print("-" * 78)
    for tag, label, a, b, c, d in rows:
        print("%-12s %-20s %10.2e %10.2e %10.2e %10.2e" % (tag, label, a, b, c, d))

    print("\nrate source equivalence (gyro vs differentiated attitude, driven\n"
          "with a trajectory where the two are the same signal)\n")
    print("%-12s %12s %s" % ("tag", "max |d a|", "ok"))
    print("-" * 34)
    for tag, err, ok in check_rate_source(host, selected, args.steps, args.tol_act):
        print("%-12s %12.2e %s" % (tag, err, "yes" if ok else "NO"))
        if not ok:
            failures.append("%s: rate sources disagree by %.3e" % (tag, err))

    if not args.keep_lib and os.path.exists(lib_path):
        os.remove(lib_path)

    if failures:
        print("\nFAILED:")
        for f in failures:
            print("  " + f)
        return 1
    print("\nAll variants match the training code.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
