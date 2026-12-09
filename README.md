<div align="center">

# Efficient Quadrotor Control via Policy-Guided Reinforcement Learning on Embedded Platforms

**Felipe Kataoka Ishikawa, Bojan Mavkov, Guillaume Allibert**

*Université Côte d’Azur, Laboratory I3S*

[![Paper](https://img.shields.io/badge/Paper-Mechatronics-b31b1b.svg)](#citation)
[![Video](https://img.shields.io/badge/Video-YouTube-red.svg)](https://youtu.be/wVPvYGx13co)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Crazyflie%202.1-00a0e4.svg)](https://www.bitcraze.io/products/crazyflie-2-1/)

[Paper](#citation) | [Video](https://youtu.be/wVPvYGx13co) | [Quick start](#quick-start) | [Results](#results)

<img src="media/cf_fly.png" alt="Crazyflie 2.1 tracking a figure-eight trajectory under the PAG controller" width="640">

</div>

---

Perturbed Action Guided (PAG) reinforcement learning for quadrotor control. Any
stable controller acts as a **guide**; the agent learns only a small bounded
**perturbation** around it. Exploration stays in a safe region near the guide,
which improves sample efficiency and training safety, and the resulting network
is small enough to run in real time on the Crazyflie's microcontroller.

```
u = clip( u_guide + φ · tanh(MLP([obs, u_guide])) , −1, 1 ),    φ = 0.3
```

This repository covers the whole path: training the policies in simulation,
exporting them to C, verifying the port against the training code, and
measuring what they cost on the drone. The six evaluated policies are also
bundled as trained checkpoints, so the embedded half reproduces without
retraining.

## Table of contents

- [Controllers](#controllers)
- [What runs onboard](#what-runs-onboard)
- [Results](#results)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [Deployment notes](#deployment-notes)
- [Onboard parameters and logs](#onboard-parameters-and-logs)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Controllers

| id | tag | controller | MLP input |
|----|-----|-----------|-----------|
| 0 | `cf_pid` | stock Crazyflie cascaded PID (takeoff and safety fallback) | — |
| 1 | `sim_pid` | the PAG guide alone, C port of `PIDController.py` | — |
| 2 | `td3_64_64` | TD3 alone `[64,64]` | 24 (obs) |
| 3 | `pag_64_64` | PAG `[64,64]` | 28 (obs + guide action) |
| 4 | `pag_32_32` | PAG `[32,32]` | 28 |
| 5 | `pag_32_15` | PAG `[32,15]` | 28 |
| 6 | `pag_16_16` | PAG `[16,16]` | 28 |
| 7 | `pag_16_8` | PAG `[16,8]` | 28 |

## What runs onboard

The controller is an out-of-tree module of the Bitcraze firmware and executes
inside the stabilizer task. That task runs at 1 kHz; the policy is evaluated at
the 100 Hz rate used during training and the motor command is held in between,
reproducing the simulator's zero-order hold.

```
state_t + sensorData_t + setpoint_t
        │
        ▼  pag_obs.c      24-dim observation, normalised as in training
        ▼  pag_pid.c      guide action a_PID ∈ [−1,1]⁴   (single-rotor thrusts)
        ▼  pag_nn.c       three dense tanh layers on [obs, a_PID]
        ▼                 a = clip(a_PID + φ·tanh(MLP), −1, 1)
        ▼  pag_controller.c   rotor thrusts → (thrust, torques) → control_t
```

Weights are `const float` arrays in flash; activations live in two static
buffers, so inference does no dynamic allocation and its cost is deterministic.
`powerDistributionForce` is an unimplemented stub for the quadrotor platform in
the firmware used here, so the four rotor thrusts are folded into the equivalent
collective thrust and body torques and emitted as `controlModeForceTorque`,
which `powerDistributionForceTorque()` inverts exactly before applying the
platform's PWM/thrust calibration and battery-voltage compensation. No core
firmware patch is needed.

Anything unexpected hands the motors straight back to the stock PID: a
non-finite action, a setpoint that is not absolute x/y/z, or a switch request
below 15 cm.

## Results

`results/` holds the measurements behind the paper's table. Flash and RAM are
the marginal cost over an image containing only the stock PID; percentages are
of the 1008 kB of application flash and 128 kB of RAM on the STM32F405.
`t_inf` is the mean over ~6 s of operation at 60 Hz, measured with the DWT cycle
counter with the complete firmware running.

| controller | params | flash  | `t_inf` | % of a 1 kHz tick |
|---|---|---|---|-----|
| PID alone | 0 | 1 632 B (0.16 %) | 20.5 µs | 2 % |
| TD3 `[64,64]` | 6 020 | 25 264 B (2.45 %)  | 597.7 µs | 60 % |
| PAG `[64,64]` | 6 276 | 27 912 B (2.70 %) | - | - % |
| PAG `[32,32]` | 2 116 | 11 272 B (1.09 %) | 266.8 µs | 27 % |
| PAG `[32,15]` | 1 487 | 8 756 B (0.85 %)  | 188.1 µs | 19 % |
| PAG `[16,16]` | 804 | 6 024 B (0.58 %)  | 122.1 µs | 12 % |
| PAG `[16,8]` | 636 | 5 352 B (0.52 %)  | 101.1 µs | 10 % |

Fitting `t_inf = a·MACs + b·tanh_calls` across the six networks gives
**11.9 cycles per MAC** and **231 cycles per `tanhf()`** at 168 MHz, residuals
under 4 %. The small networks are roughly half transcendental. The firmware is built `-Os`; `make PAG_OPT=-O2` recompiles only
these objects for speed.

### Validation against flight

`results/flight_sim_pid_live.csv` is a 12 s hover with the guide driving the
motors; `results/flight_pag_16_8_shadow.csv` is PAG `[16,8]` evaluated at 100 Hz
while the stock PID flies. In-flight timing agrees with the bench figures:

| | bench | in flight | |
|---|---|---|---|
| `sim_pid` mean | 20.53 µs | 21.66 µs | +5.5 % |
| `sim_pid` min | 20.10 µs | 20.41 µs | **+1.5 %** |
| `pag_16_8` mean | 101.1 µs | 107.8 µs | +6.6 % |

The minima agree to 1.5 % — that is the uncontended cost of the algorithm. The
gap in the mean is contention from the rest of the tick.

## Installation

```bash
git clone https://github.com/felipe-kataishi/guided-rl-crazyflie.git
cd guided-rl-crazyflie
pip install -e .                  # simulation + training + embedded tooling
# embedded half only (no gymnasium, no stable-baselines3):
pip install -e ".[embedded]"
```

Flashing additionally needs `gcc-arm-none-eabi` and a checkout of
[crazyflie-firmware](https://github.com/bitcraze/crazyflie-firmware).

## Quick start

### 1. Train (optional — checkpoints are bundled)

```bash
cd gym_pybullet_drones/RL
python3 main_learn.py --environment waypointtracking --algo td3_guide \
        --phi 0.3 --obs kin_v2 --act srt --cpu 1 --training_steps 10e6
```

`--algo` selects `td3`, `sac`, `ppo` or their `_guide` (PAG) variants;
`sequential_main_training_td3_guide.sh` reproduces the φ sweep of Fig. 6.
Checkpoints land under `RL/callback/<ENV>_<ALGO>/<OBS>_<ACT>/<timestamp>/`.
Copy a `best_model.zip` into `checkpoints/<tag>/` to export it.

> **The guide controller is hard-coded, and not to the PID.** It is selected in
> three places, currently set as follows:
>
> | file | line | current |
> |---|---|---|
> | `envs/WaypointTrackingAviary.py` | 104 | `LQRControl` |
> | `centered_td3/custom_td3.py` | 140 | `LQRControl` |
> | `centered_sac/custom_sac.py` | 164 | `PIDControl` |
>
> In each case the alternative sits commented out on the neighbouring line.
> **Training `td3_guide` as shipped produces an LQR-guided policy, not the
> PID-guided one the bundled checkpoints contain.** Switch all three to
> `PIDControl` before reproducing the PID-TD3 results.
> *TODO: make this a command-line option instead.*

### 2. Export the policies

```bash
python3 export_policies.py
```

Reads each bundled `best_model.zip` with `zipfile` + `torch` (no SB3, gymnasium
or CUDA needed) and writes `firmware/generated/pag_weights.{c,h}` plus a
manifest. The generated files are committed, so this step is only needed if the
checkpoints change. The exporter refuses a checkpoint whose input dimension
does not match the variant.

### 3. Verify the C against the training code

```bash
python3 tools/verify_c_vs_python.py --steps 400
```

Compiles the *same* translation units that are flashed into a host shared
library, drives them with a scripted state trajectory, and compares the
observation, the guide, the network output and the final action against the
training code — importing `envs/expert/PIDController.py` from this repository,
so the firmware is checked against the actual guide rather than a copy of it.
The two modules are loaded directly from their files, so the check needs
neither gymnasium nor stable-baselines3.

Expected: every variant agrees to **≤ 2·10⁻⁶**, i.e. float32 rounding.

### 4. Build and flash

```bash
cd firmware
make CRAZYFLIE_BASE=/path/to/crazyflie-firmware -j8
cfloader flash build/cf2.bin stm32-fw -w radio://0/80/2M/E7E7E7E7E7
```

A plain `make` builds the all-variants image, with every controller selectable
at runtime through `pag.ctrl`. Requires `gcc-arm-none-eabi`.

### 5. Measure

```bash
python3 tools/build_variants.py              # flash/RAM per variant -> results/
python3 tools/bench_onboard.py               # inference time, drone on the bench
python3 tools/summarize.py                   # merged table + LaTeX
```

`build_variants.py` builds one image per variant by rewriting
`firmware/pag_build.h`, and restores it to the all-variants default when it
finishes. `bench_onboard.py` defaults to `--mode dry`: the controller runs the
selected policy at 100 Hz inside the stabilizer task and discards the result,
with the motors on the stock PID.

### 6. Fly

```bash
python3 tools/fly_hover.py --variants sim_pid --shadow --mass 0.031
python3 tools/fly_hover.py --variants sim_pid --mass 0.031 --hover 12
```

Takes off on the stock PID, switches controller, logs at 50 Hz to CSV, lands.
Always shadow a variant first: the policy runs on the live setpoint and its
output is logged while the stock PID keeps flying, which costs nothing if the
sim-to-real mapping is wrong. Shadow mode also reproduces the real CPU load, so
it is how to check whether `[64,64]` overruns the tick before committing to it.

Written for Lighthouse positioning and the onboard Kalman estimator; any
estimator that gives the firmware a position works.

## Deployment notes

Three things cost us hardware before they were understood. They are properties
of the sim-to-real transfer, not of the method.

**Pitch needs exactly one sign flip, not two.** `state->attitude.pitch` is
positive nose-up, while the simulator's convention is positive nose-down, so the
*angle* is negated. The *rate* must then not be negated as well: the firmware's
own PID feeds `-gyro.y` to its rate loop, so `d(sim_pitch)/dt = +gyro.y`.
Negating both double-negates the derivative — the proportional term still points
the right way, so static checks pass, but the derivative feeds back positively
and pitch diverges exponentially while roll, which needs no flip, stays bounded.
`pag.cvChk` guards this onboard by comparing the gyro rate against the
differentiated attitude; `fly_hover.py` refuses to hand over if it is set.

**The guide's attitude-rate term is not flyable as written.** `PIDController.py`
computes it as `(rpy − last_rpy)/dt`, which is exact in simulation but
differentiates a Kalman estimate on hardware: at 100 Hz with `D_COEFF_TOR` of
20000, a tenth of a degree of jitter becomes a saturated torque command.
`pag.rateSrc = 1` (the default) takes the rate from the gyroscope instead, which
measures the same quantity and is already in the observation.

**The guide cannot absorb a mass error.** `integral_pos_e[2]` is clipped to
±0.15 with `I_COEFF_FOR` of 0.03, so the integral contributes at most 0.0045 N.
The policies command the thrust that hovers the simulated airframe, so pass the
measured mass with `--mass`; the collective is scaled by `mass / 0.027`. Battery
droop needs no handling — the firmware compensates every motor command
downstream of the controller.

## Repository layout

```
gym_pybullet_drones/     simulation and training
  envs/                  BaseAviary, BaseRLAviary, WaypointTrackingAviary
  envs/expert/           guide controllers: PID, LQR, backstepping, MPC
  centered_td3/          PAG-TD3: actor centred on the guide, bounded by phi
  centered_sac/          PAG-SAC
  centered_ppo/          PAG-PPO
  control/               stock Crazyflie controllers (DSL PID, CTBR)
  RL/main_learn.py       training entry point
  RL/TrajectoryGenerator/  training and evaluation reference trajectories
  assets/                cf2x/cf2p URDFs and mesh
  configs/algos/         per-algorithm hyperparameters
pag_variants.py          variant ids and checkpoints (single source of truth)
export_policies.py       best_model.zip -> C weight arrays
checkpoints/<tag>/       trained policies + SOURCE.txt provenance
firmware/
  pag_config.h           every constant, with its source in the environment
  pag_build.h            which variant(s) this image contains
  pag_obs.{c,h}          24-dim observation
  pag_pid.{c,h}          guide, C port of PIDController.py
  pag_nn.{c,h}           tanh-MLP inference
  pag_policy.{c,h}       obs -> guide -> network -> action
  pag_controller.c       firmware glue, timing, params/logs, safety
  pag_bench.c            app entry point + bench-top benchmark
  generated/             pag_weights.{c,h} (generated, committed)
tools/                   verification, per-variant builds, bench, flight, summary
results/                 the measurements behind the paper's table
```

## Onboard parameters and logs

| parameter | meaning |
|---|---|
| `pag.ctrl` | controller to run (0–7) |
| `pag.dry` | 0 off, 1 bench (synthetic target), 2 shadow (live setpoint) |
| `pag.rateSrc` | guide rate source: 0 differentiate attitude, 1 gyro (default) |
| `pag.thrScale`, `pag.torScale` | collective and torque scales |
| `pag.adapt`, `pag.adaptK` | online thrust-bias estimator (off by default) |
| `pag.phiScale` | scale on the network correction, 1.0 = policy as trained |
| `pag.keepPid` | keep the stock PID converged for a bumpless fallback |

| log | meaning |
|---|---|
| `pag.cycTot/cycObs/cycGde/cycNn` | core cycles for the update and each stage |
| `pag.usMin/usAvg/usMax` | the same in microseconds (168 MHz) |
| `pag.hz` | measured policy rate — should read 60 |
| `pag.stat` | status bits, see `PAG_ST_*` in `pag_controller.h` |
| `pag.cvChk` | sensor-convention check, must read 0 |
| `pag.a0..a3`, `pag.g0..g3` | final and guide rotor commands |

## Environment used for the reported measurements

| | |
|---|---|
| vehicle | Crazyflie 2.1, Lighthouse positioning |
| MCU | STM32F405, 168 MHz, 1008 kB application flash, 128 kB RAM |
| firmware | Bitcraze crazyflie-firmware — **2025-02** |
| toolchain | `arm-none-eabi-gcc` 9.2.1 |
| host | Python 3.8 |

## Citation
```bibtex
@article{Ishikawa2027,
  title   = {Efficient Quadrotor Control via Policy-Guided Reinforcement
             Learning on Embedded Platforms},
  author  = {Ishikawa, Felipe Kataoka and Mavkov, Bojan and Allibert, Guillaume},
  journal = {Mechatronics},
  year    = {2027},
  doi     = {<-TODO->}
}
```

See also [`CITATION.cff`](CITATION.cff).

## Acknowledgements

The simulation environment builds on
[gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones), the RL
algorithms on [stable-baselines3](https://github.com/DLR-RM/stable-baselines3),
and the embedded controller on the Bitcraze
[crazyflie-firmware](https://github.com/bitcraze/crazyflie-firmware)
out-of-tree controller interface.

This work has been supported by the French government, through the France 2030 investment plan managed by the Agence Nationale de la Recherche, as part of the "UCA DS4H" project, reference ANR-17-EURE-0004, by the French National Research Agency through the ANR project DEVIN ANR-23-IAS2-0001, and partially supported by the project ANR-25-PERO-0002 of the Robotics PEPR.

## License

[MIT](LICENSE). Portions of `gym_pybullet_drones/` derive from
[gym-pybullet-drones](https://github.com/utiasDSL/gym-pybullet-drones)
(MIT, Copyright (c) 2020 Jacopo Panerati).
