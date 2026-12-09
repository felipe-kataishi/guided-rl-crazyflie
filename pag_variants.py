"""Single source of truth for the controller variants benchmarked on the Crazyflie 2.1.

Every other script in this folder (exporter, C/Python verification, firmware build,
flight logger, plotting) imports ``VARIANTS`` from here so that the numeric ids used
in the firmware ``pag.ctrl`` parameter can never drift away from the checkpoints.

Controller kinds
----------------
``cf_pid``   The stock Crazyflie cascaded PID shipped with the firmware.  Used to take
             off and as the safety fallback; it is *not* one of the measured policies
             but it is what the drone flies with before the switch.
``sim_pid``  The C port of ``gym_pybullet_drones/envs/expert/PIDController.py`` -- the
             PAG guide running on its own.  This is the "PID alone" condition.
``td3``      A plain TD3 actor: ``a = tanh(MLP(obs))``, 24 inputs.
``pag``      Policy-Augmented Guide: ``a = clip(a_pid + phi * tanh(MLP([obs, a_pid])), -1, 1)``
             with 24 + 4 = 28 inputs.  ``phi`` comes from ``main_learn.py:DEFAULT_PHI``.
"""

from collections import namedtuple

Variant = namedtuple("Variant", "id tag kind label checkpoint phi")

#: Checkpoints are bundled as ``checkpoints/<tag>/best_model.zip`` so that this
#: repository is self-contained.  The ``checkpoint`` field of each Variant below
#: keeps the path of the original training run for provenance; the same string
#: is repeated in each ``checkpoints/<tag>/SOURCE.txt``.
CHECKPOINT_ROOT = "checkpoints"
TRAINING_ROOT = "gym_pybullet_drones/RL/callback"

#: Observation layout shared by every measured variant (``ObservationType.KIN_V2``):
#: 12 kinematic + 2x3 past position errors + 3 target position + 3 target velocity.
OBS_DIM = 24
ACT_DIM = 4

#: ``main_learn.py``:DEFAULT_PHI at the time these agents were trained.
PHI = 0.3

VARIANTS = [
    Variant(0, "cf_pid", "cf_pid", "Crazyflie stock PID", None, 0.0),
    Variant(1, "sim_pid", "sim_pid", "PID alone", None, 0.0),
    Variant(
        2, "td3_64_64", "td3", "TD3 alone [64,64]",
        "WAYPOINTTRACKING_Env_TD3/OBS_KIN_V2_ACT_SRT/Paper/06.02.2025_09.30.03", 0.0,
    ),
    Variant(
        3, "pag_64_64", "pag", "PID+TD3 [64,64]",
        "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/02.07.2025_16.25.11", PHI,
    ),
    Variant(
        4, "pag_32_32", "pag", "PID+TD3 [32,32]",
        "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/03.24.2025_18.15.30", PHI,
    ),
    Variant(
        5, "pag_32_15", "pag", "PID+TD3 [32,15]",
        "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/03.24.2025_18.16.43", PHI,
    ),
    Variant(
        6, "pag_16_16", "pag", "PID+TD3 [16,16]",
        "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/03.27.2025_09.50.01", PHI,
    ),
    Variant(
        7, "pag_16_8", "pag", "PID+TD3 [16,8]",
        "WAYPOINTTRACKING_Env_TD3_GUIDE/OBS_KIN_V2_ACT_SRT/03.27.2025_09.51.25", PHI,
    ),
]

#: Variants that carry a neural network (i.e. need weights exported).
NN_VARIANTS = [v for v in VARIANTS if v.kind in ("td3", "pag")]

#: Variants that are actually measured (the stock PID is only the takeoff controller).
MEASURED_VARIANTS = [v for v in VARIANTS if v.kind != "cf_pid"]


def by_tag(tag):
    for v in VARIANTS:
        if v.tag == tag:
            return v
    raise KeyError(tag)


def by_id(variant_id):
    for v in VARIANTS:
        if v.id == variant_id:
            return v
    raise KeyError(variant_id)


def checkpoint_path(variant, root=None):
    """Path to a variant's bundled checkpoint, or None if it has no network."""
    import os
    if variant.kind not in ("td3", "pag"):
        return None
    base = root or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, CHECKPOINT_ROOT, variant.tag, "best_model.zip")


def input_dim(variant):
    """Number of floats fed to the MLP of ``variant`` (0 if it has no network)."""
    if variant.kind == "pag":
        return OBS_DIM + ACT_DIM
    if variant.kind == "td3":
        return OBS_DIM
    return 0
