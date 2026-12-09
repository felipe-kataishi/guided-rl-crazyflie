/**
 * pag_controller.c - out-of-tree Crazyflie controller for the PAG benchmark.
 *
 * Responsibilities, in order:
 *   1. translate the firmware's state/setpoint into the simulator's conventions
 *   2. run the selected controller at 60 Hz (the rate the agents were trained at)
 *   3. turn the four normalised rotor thrusts back into a control_t
 *   4. time every stage with the DWT cycle counter and publish the result
 *   5. never make the drone unflyable: anything unexpected hands control back
 *      to the stock cascaded PID
 */
#include <math.h>
#include <stdbool.h>
#include <string.h>

#include "stm32f4xx.h"          /* DWT, CoreDebug */
#include "platform_defaults.h"  /* ARM_LENGTH */

#include "controller.h"
#include "controller_pid.h"
#include "log.h"
#include "param.h"
#include "stabilizer_types.h"

#include "pag_config.h"
#include "pag_controller.h"
#include "pag_policy.h"

#define DEG2RAD_F (0.01745329252f)

/* ------------------------------------------------------------------------ */
/* State                                                                     */
/* ------------------------------------------------------------------------ */
static pag_policy_t policy;

static uint8_t variantRequest = PAG_VAR_CF_PID;  /* written by the host     */
static uint8_t variantActive  = PAG_VAR_CF_PID;
static uint8_t keepPidWarm    = 1;   /* keep the stock PID's integrators live */

/* Airframe scaling, see pag_config.h. thrustScale is the fixed value the host
 * sets from the measured mass; thrustScaleEff is what is actually applied and
 * equals thrustScale unless the online estimator is enabled. */
static float thrustScale     = PAG_THRUST_SCALE_DEFAULT;
static float torqueScale     = PAG_TORQUE_SCALE_DEFAULT;
static float thrustScaleEff  = PAG_THRUST_SCALE_DEFAULT;
static float massEstimate    = PAG_MASS;
static uint8_t adaptEnable   = 0;
static float adaptGain       = PAG_ADAPT_GAIN_DEFAULT;
static uint8_t resetStatsReq  = 0;
static uint8_t statusBits     = 0;
/*
 * 0 off, 1 bench (synthetic hover target), 2 shadow (live setpoint).
 *
 * Shadow mode is how a controller gets validated before it is ever allowed to
 * drive the motors: the policy runs on the real setpoint and the real state,
 * its output is logged, and the stock PID keeps flying the drone.  Comparing
 * pag.thrSi against the thrust the motors are actually producing gives the
 * sim-to-real thrust ratio directly, with nothing at risk.
 */
static uint8_t dryRun         = 0;
#define PAG_DRY_OFF    0
#define PAG_DRY_BENCH  1
#define PAG_DRY_SHADOW 2

static uint8_t rateSource = PAG_RATE_SOURCE_DEFAULT;
static float phiScale = 1.0f;   /* network authority, see pag_policy.h */

static uint16_t rateAccum = 0;       /* 60 Hz Bresenham accumulator */
static control_t heldControl;        /* zero-order hold between policy ticks */
static bool heldValid = false;

/* Timing, in core cycles (1 cycle = 1/168 us on the STM32F405). */
static uint32_t cycObs, cycGuide, cycNn, cycTot;
static uint32_t cycTotMin = 0xFFFFFFFFu;
static uint32_t cycTotMax = 0;
static uint64_t cycTotSum = 0;
static uint32_t cycTotCount = 0;
static float usAvg, usMin, usMax, usTot;

static uint16_t nonFiniteCount = 0;
static uint16_t policyHz = 0;        /* measured policy rate, sanity check */
static uint16_t hzCounter = 0;
static uint32_t hzWindowStart = 0;

/* Published copies of the action vectors (handy when tuning the sim2real gap) */
static float logAction[PAG_ACT_DIM];
static float logGuide[PAG_ACT_DIM];
static float logThrustSi;

static const uint32_t cpuHz = PAG_CPU_HZ;
static const int8_t buildVariant = PAG_VARIANT;

/* ------------------------------------------------------------------------ */
/* Cycle counter                                                             */
/* ------------------------------------------------------------------------ */
uint32_t pagCycles(void)
{
  return DWT->CYCCNT;
}

static void pagCyclesInit(void)
{
  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

bool pagControllerIsStockPid(void)
{
  return variantActive == PAG_VAR_CF_PID;
}

static void resetStats(void)
{
  cycTotMin = 0xFFFFFFFFu;
  cycTotMax = 0;
  cycTotSum = 0;
  cycTotCount = 0;
  usAvg = usMin = usMax = usTot = 0.0f;
  nonFiniteCount = 0;
  statusBits &= PAG_ST_POLICY_ACTIVE;
}

static void switchTo(uint8_t variant)
{
  if (variant == variantActive) {
    return;
  }
  if (variant == PAG_VAR_CF_PID) {
    /* Hand back to the stock PID.  Its state has been kept warm while the
     * policy was flying (keepPidWarm), so no re-init and no thrust dip. */
    variantActive = PAG_VAR_CF_PID;
    variantRequest = PAG_VAR_CF_PID;
    heldValid = false;
    statusBits &= ~PAG_ST_POLICY_ACTIVE;
    return;
  }
  if (pagPolicyReset(&policy, variant) != 0) {
    statusBits |= PAG_ST_SWITCH_REJECTED;
    variantRequest = variantActive;
    return;
  }
  pagPolicySetRateSource(&policy, rateSource);
  pagPolicySetPhiScale(&policy, phiScale);
  /* Start every handover from the fixed scale, not from wherever the estimator
   * drifted on the previous variant. */
  thrustScaleEff = thrustScale;
  massEstimate = PAG_MASS * thrustScaleEff;
  variantActive = variant;
  heldValid = false;
  rateAccum = 0;
  statusBits |= PAG_ST_POLICY_ACTIVE;
  resetStats();
}

/* ------------------------------------------------------------------------ */
/* Rotor thrusts -> control_t                                                */
/* ------------------------------------------------------------------------ */
/*
 * powerDistributionForce (controlModeForce) is still a stub for the quadrotor
 * platform, so the four rotor forces are expressed as the equivalent collective
 * thrust and body torques.  powerDistributionForceTorque() inverts this exactly,
 * recovering the same four forces before applying Bitcraze's PWM calibration --
 * see power_distribution_quadrotor.c.
 *
 * The collective and the torques are scaled separately -- see the airframe
 * scaling note in pag_config.h.  Both are applied after the policy, so the
 * observation, the action and the measured inference time are untouched.
 */
static void thrustsToControl(const float f[PAG_ACT_DIM], control_t *control)
{
  const float arm = 0.707106781f * ARM_LENGTH;
  const float st = thrustScaleEff;
  const float sq = torqueScale;

  control->thrustSi = st * (f[0] + f[1] + f[2] + f[3]);
  control->torqueX  = sq * arm * (-f[0] - f[1] + f[2] + f[3]);
  control->torqueY  = sq * arm * (-f[0] + f[1] + f[2] - f[3]);
  control->torqueZ  = sq * PAG_THRUST_TO_TORQUE * (-f[0] + f[1] - f[2] + f[3]);
  control->controlMode = controlModeForceTorque;
}

/*
 * Online thrust-bias estimate.
 *
 * The guide cannot absorb a mass error on its own: PIDController.py clips
 * integral_pos_e[2] to +-0.15 and I_COEFF_FOR is 0.03, so the integral term can
 * contribute at most 0.0045 N -- about a tenth of the 0.039 N that 27 g versus
 * 31 g costs.  Everything else shows up as a steady-state sag.
 *
 * Feeding the altitude error into the collective scale restores the integral
 * action the simulator did not need, and it absorbs whatever the mass, the
 * pwmToThrust calibration and prop wear got wrong, not just the mass.
 *
 * Off by default.  It is an adaptive outer loop that is *not* part of the
 * policy, so with it enabled a reported tracking error is partly the
 * estimator's doing.  For the measurement runs prefer a fixed pag.thrScale from
 * the measured mass, and use this to find that number or to fly robustly.
 */
static void updateThrustAdaptation(const setpoint_t *setpoint, const state_t *state)
{
  if (!adaptEnable) {
    thrustScaleEff = thrustScale;
  } else if (state->position.z > PAG_MIN_SWITCH_ALTITUDE) {
    /* Only while actually holding an altitude; during the takeoff and landing
     * ramps the error is a tracking transient, not a thrust bias. */
    const float e_z = setpoint->position.z - state->position.z;
    float s = thrustScaleEff + adaptGain * e_z * PAG_CTRL_DT;
    if (s < PAG_THR_SCALE_MIN) s = PAG_THR_SCALE_MIN;
    if (s > PAG_THR_SCALE_MAX) s = PAG_THR_SCALE_MAX;
    thrustScaleEff = s;
  }
  massEstimate = PAG_MASS * thrustScaleEff;
}

/*
 * Hand the motors back to the stock PID.  The stock controller is normally
 * kept converged every tick (keepPidWarm), but if it is not -- and every
 * bail-out path below can be reached in that state -- it has to be brought up
 * here, otherwise `stockControl` would still be the zeroed struct and the
 * drone would be commanded zero thrust in mid-air.
 */
static void handBackToStockPid(control_t *control, control_t *stock, bool *stockValid,
                               const setpoint_t *setpoint, const sensorData_t *sensors,
                               const state_t *state, const stabilizerStep_t step)
{
  if (!*stockValid) {
    controllerPidInit();
    memset(stock, 0, sizeof(*stock));
    controllerPid(stock, setpoint, sensors, state, step);
    *stockValid = true;
  }
  *control = *stock;
}

/* ------------------------------------------------------------------------ */
/* Controller entry points                                                   */
/* ------------------------------------------------------------------------ */
void controllerOutOfTreeInit(void)
{
  pagCyclesInit();
  controllerPidInit();

  variantRequest = PAG_VAR_CF_PID;
  variantActive = PAG_VAR_CF_PID;
  heldValid = false;
  rateAccum = 0;
  memset(&heldControl, 0, sizeof(heldControl));
  /* Pre-arm the policy state. sim_pid is not in a TD3-only image, so fall back
   * to whatever this image was built with. switchTo() resets it again anyway. */
  if (pagPolicyReset(&policy, PAG_VAR_SIM_PID) != 0 && PAG_VARIANT > 0) {
    pagPolicyReset(&policy, (uint8_t)PAG_VARIANT);
  }
  resetStats();
}

bool controllerOutOfTreeTest(void)
{
  return true;
}

/*
 * Sensor-convention self-check.
 *
 * verify_c_vs_python.py hands the numeric core a ready-made `omega`, so it can
 * never catch a mistake in the state_t -> simulator mapping above -- and that
 * is precisely where the pitch-rate sign error lived.  This closes the gap from
 * the other side, on the vehicle: the gyro-derived rate and the differentiated
 * attitude measure the same thing, so if a sign mapping is flipped they come
 * out equal and opposite.
 *
 * With the correct sign the residual is differentiation noise, uncorrelated
 * with the rate.  With a flipped sign the residual *is* twice the rate, so
 * <omega, residual> climbs to 2 <omega, omega>.  Comparing the two leaky
 * averages flags the axis without needing a threshold on the rate itself.
 *
 * Runs outside the timed region.
 */
static float cvNum[3], cvDen[3];
static uint8_t cvCheck;  /* bit 0 roll, bit 1 pitch, bit 2 yaw */

static void updateConventionCheck(const float rpy[3], const float omega[3])
{
  static float prevRpy[3];
  static bool prevValid = false;

  /*
   * The premise -- gyro rate == differentiated Euler angle -- only holds near
   * level.  The exact relation is e.g. yaw_dot = (q sin(roll) + r cos(roll)) /
   * cos(pitch), so at large attitudes the two genuinely differ and the check
   * fires on correct code.  It did exactly that at 60 deg of roll during a
   * tumble.  Evaluate only where the small-angle premise is sound, and never
   * latch a verdict from a manoeuvre.
   */
  const float level_limit = 20.0f * (float)M_PI / 180.0f;
  if (fabsf(rpy[0]) > level_limit || fabsf(rpy[1]) > level_limit) {
    memcpy(prevRpy, rpy, sizeof(prevRpy));
    prevValid = true;
    return;
  }

  if (prevValid) {
    for (int i = 0; i < 3; i++) {
      const float diff = (rpy[i] - prevRpy[i]) * (float)PAG_CTRL_RATE_HZ;
      const float resid = omega[i] - diff;
      cvNum[i] = 0.995f * cvNum[i] + 0.005f * omega[i] * resid;
      cvDen[i] = 0.995f * cvDen[i] + 0.005f * omega[i] * omega[i];
      if (cvDen[i] > 1e-3f && cvNum[i] > cvDen[i]) {
        cvCheck |= (uint8_t)(1u << i);
      }
    }
  }
  memcpy(prevRpy, rpy, sizeof(prevRpy));
  prevValid = true;
}

/*
 * One policy update, timed.  Returns false if the action came out non-finite.
 *
 * All input preparation happens before the first cycle read, so the measured
 * interval covers exactly the four policy stages and nothing else.
 *
 * With `syntheticTarget` the policy tracks a small orbit around wherever the
 * drone currently is instead of the live setpoint.  That is what the dry run
 * uses: a sustained metre-scale error would saturate the guide and push every
 * tanhf() down its early-exit path, which would quietly bias the timing low.
 */
static bool policyTick(const setpoint_t *setpoint, const sensorData_t *sensors,
                       const state_t *state, const stabilizerStep_t stabilizerStep,
                       bool syntheticTarget)
{
  const float pos[3] = { state->position.x, state->position.y, state->position.z };
  const float vel[3] = { state->velocity.x, state->velocity.y, state->velocity.z };
  /* state_t stores pitch negated (kalman_core.c), so the simulator's pitch --
   * positive = nose down, since R = Rz Ry Rx puts the body x axis at
   * (cos p, 0, -sin p) -- is minus the firmware's. Roll and yaw carry over. */
  const float rpy[3] = { state->attitude.roll * DEG2RAD_F,
                         -state->attitude.pitch * DEG2RAD_F,
                         state->attitude.yaw * DEG2RAD_F };
  /*
   * The rates have to be differentiated from *those* angles, which is where
   * this went wrong once and cost an airframe.
   *
   * controller_pid.c feeds its rate loop -gyro.y, i.e. the firmware treats
   * -gyro.y as d(state->attitude.pitch)/dt.  Since sim pitch is minus the
   * firmware's, d(sim_pitch)/dt = -(-gyro.y) = +gyro.y.  Negating gyro.y here
   * as well double-negates it: the proportional term still pointed the right
   * way, but the derivative term fed back positively, and from a level hover
   * the pitch axis diverged exponentially -- doubling every ~50 ms -- while
   * roll, which needs no flip on either quantity, stayed perfectly bounded.
   *
   * The simulator observes PyBullet's world-frame angular velocity; near hover
   * it is within a few percent of the body rates the gyro gives.
   */
  const float omega[3] = { sensors->gyro.x * DEG2RAD_F,
                           sensors->gyro.y * DEG2RAD_F,
                           sensors->gyro.z * DEG2RAD_F };

  float tpos[3], tvel[3];
  if (syntheticTarget) {
    const float phase = (float)stabilizerStep * 0.01f;
    tpos[0] = pos[0] + 0.05f * sinf(phase);
    tpos[1] = pos[1] + 0.05f * cosf(phase);
    tpos[2] = pos[2] + 0.05f * sinf(0.7f * phase);
    tvel[0] = tvel[1] = tvel[2] = 0.0f;
  } else {
    tpos[0] = setpoint->position.x;
    tpos[1] = setpoint->position.y;
    tpos[2] = setpoint->position.z;
    tvel[0] = setpoint->velocity.x;
    tvel[1] = setpoint->velocity.y;
    tvel[2] = setpoint->velocity.z;
  }

  const uint32_t t0 = pagCycles();
  pagPolicyObserve(&policy, pos, vel, rpy, omega, tpos, tvel);
  const uint32_t t1 = pagCycles();
  pagPolicyGuide(&policy);
  const uint32_t t2 = pagCycles();
  pagPolicyNetwork(&policy);
  const uint32_t t3 = pagCycles();
  pagPolicyCombine(&policy);
  const uint32_t t4 = pagCycles();

  cycObs = t1 - t0;
  cycGuide = t2 - t1;
  cycNn = t3 - t2;
  cycTot = t4 - t0;

  for (int i = 0; i < PAG_ACT_DIM; i++) {
    if (!isfinite(policy.action[i])) {
      nonFiniteCount++;
      statusBits |= PAG_ST_FB_NONFINITE;
      return false;
    }
  }

  if (cycTot < cycTotMin) cycTotMin = cycTot;
  if (cycTot > cycTotMax) cycTotMax = cycTot;
  cycTotSum += cycTot;
  cycTotCount++;
  const float usPerCycle = 1e6f / (float)PAG_CPU_HZ;
  usTot = (float)cycTot * usPerCycle;
  usMin = (float)cycTotMin * usPerCycle;
  usMax = (float)cycTotMax * usPerCycle;
  usAvg = (float)((double)cycTotSum / (double)cycTotCount) * usPerCycle;
  if (cycTot > PAG_CPU_HZ / RATE_MAIN_LOOP) {
    statusBits |= PAG_ST_TICK_OVERRUN;
  }

  /* measured rate, one update per second */
  hzCounter++;
  if (stabilizerStep - hzWindowStart >= RATE_MAIN_LOOP) {
    policyHz = hzCounter;
    hzCounter = 0;
    hzWindowStart = stabilizerStep;
  }

  memcpy(logAction, policy.action, sizeof(logAction));
  memcpy(logGuide, policy.guide, sizeof(logGuide));

  updateConventionCheck(rpy, omega);
  return true;
}

void controllerOutOfTree(control_t *control, const setpoint_t *setpoint,
                         const sensorData_t *sensors, const state_t *state,
                         const stabilizerStep_t stabilizerStep)
{
  if (resetStatsReq) {
    resetStats();
    resetStatsReq = 0;
  }

  /* Keep the stock PID's cascade converged so a fallback is bumpless.  Its
   * output is discarded while a policy is flying. */
  control_t stockControl;
  bool stockValid = false;
  if ((variantActive == PAG_VAR_CF_PID) || keepPidWarm) {
    memset(&stockControl, 0, sizeof(stockControl));
    controllerPid(&stockControl, setpoint, sensors, state, stabilizerStep);
    stockValid = true;
  }

  /* --- dry run: time a controller without ever driving the motors ------- */
  /*
   * This is the bench measurement.  It runs the policy where it actually
   * matters -- inside the stabilizer task, at 60 Hz, paced by the 1 kHz loop
   * -- and throws the result away.  No scheduler games, no interrupt masking,
   * and by construction it cannot starve the stabilizer, because it *is* the
   * stabilizer.  The motors stay on the stock PID throughout.
   */
  if (dryRun != PAG_DRY_OFF && variantActive == PAG_VAR_CF_PID) {
    if (variantRequest > PAG_VAR_CF_PID) {
      if (policy.variant != variantRequest) {
        if (pagPolicyReset(&policy, variantRequest) != 0) {
          statusBits |= PAG_ST_SWITCH_REJECTED;
          dryRun = PAG_DRY_OFF;
        } else {
          pagPolicySetRateSource(&policy, rateSource);
          pagPolicySetPhiScale(&policy, phiScale);
          resetStats();
        }
      }
      if (dryRun != PAG_DRY_OFF) {
        rateAccum += PAG_CTRL_RATE_HZ;
        if (rateAccum >= RATE_MAIN_LOOP) {
          rateAccum -= RATE_MAIN_LOOP;
          /* Shadow mode follows the live setpoint so its output can be
           * compared against what is actually holding the drone up. */
          const bool synthetic = (dryRun == PAG_DRY_BENCH);
          if (policyTick(setpoint, sensors, state, stabilizerStep, synthetic)) {
            /* Fixed scale, never the adaptive one: the point of shadow mode is
             * to measure the ratio, which an adapting scale would hide. */
            thrustScaleEff = thrustScale;
            massEstimate = PAG_MASS * thrustScaleEff;
            float thrust_n[PAG_ACT_DIM];
            pagActionToThrust(policy.action, thrust_n);
            control_t shadow;
            thrustsToControl(thrust_n, &shadow);
            logThrustSi = shadow.thrustSi;  /* logged, never applied */
          }
        }
      }
    }
    handBackToStockPid(control, &stockControl, &stockValid, setpoint, sensors,
                       state, stabilizerStep);
    return;
  }

  /* --- requested switch ------------------------------------------------- */
  if (variantRequest != variantActive) {
    const bool airborne = state->position.z > PAG_MIN_SWITCH_ALTITUDE;
    if (variantRequest == PAG_VAR_CF_PID || airborne) {
      switchTo(variantRequest);
    } else {
      statusBits |= PAG_ST_SWITCH_REJECTED;
      variantRequest = variantActive;
    }
  }

  if (variantActive == PAG_VAR_CF_PID) {
    handBackToStockPid(control, &stockControl, &stockValid, setpoint, sensors,
                       state, stabilizerStep);
    return;
  }

  /* --- the policies only make sense with an absolute position setpoint --- */
  if (setpoint->mode.x != modeAbs || setpoint->mode.y != modeAbs ||
      setpoint->mode.z != modeAbs) {
    statusBits |= PAG_ST_FB_SETPOINT;
    switchTo(PAG_VAR_CF_PID);
    handBackToStockPid(control, &stockControl, &stockValid, setpoint, sensors,
                       state, stabilizerStep);
    return;
  }

  /* --- 60 Hz policy tick ------------------------------------------------- */
  rateAccum += PAG_CTRL_RATE_HZ;
  if (rateAccum >= RATE_MAIN_LOOP) {
    rateAccum -= RATE_MAIN_LOOP;

    if (!policyTick(setpoint, sensors, state, stabilizerStep, false)) {
      switchTo(PAG_VAR_CF_PID);
      handBackToStockPid(control, &stockControl, &stockValid, setpoint, sensors,
                         state, stabilizerStep);
      return;
    }

    updateThrustAdaptation(setpoint, state);

    float thrust_n[PAG_ACT_DIM];
    pagActionToThrust(policy.action, thrust_n);
    thrustsToControl(thrust_n, &heldControl);
    heldValid = true;
    logThrustSi = heldControl.thrustSi;
  }

  if (!heldValid) {
    /* First stabilizer ticks after a switch, before the first policy tick. */
    handBackToStockPid(control, &stockControl, &stockValid, setpoint, sensors,
                       state, stabilizerStep);
    return;
  }
  *control = heldControl;
}

/* ------------------------------------------------------------------------ */
/* Parameters and logs                                                       */
/* ------------------------------------------------------------------------ */
PARAM_GROUP_START(pag)
/**
 * @brief Controller to run: 0 stock PID, 1 PID alone, 2 TD3 [64,64],
 *        3..7 PID+TD3 [64,64] [32,32] [32,15] [16,16] [16,8]
 */
PARAM_ADD_CORE(PARAM_UINT8, ctrl, &variantRequest)
/** @brief Controller actually running (read back after a switch) */
PARAM_ADD_CORE(PARAM_UINT8 | PARAM_RONLY, active, &variantActive)
/** @brief Keep the stock PID converged while a policy flies (bumpless fallback) */
PARAM_ADD(PARAM_UINT8, keepPid, &keepPidWarm)
/**
 * @brief Rotor force scale, m_real / m_sim (default 1.0)
 *
 * The policies command the thrust that hovers the 27 g drone from cf2x.urdf.
 * If the real airframe is heavier it will settle below the setpoint; set this
 * to measured_mass / 0.027 to cancel the offset.
 */
PARAM_ADD(PARAM_FLOAT, thrScale, &thrustScale)
/**
 * @brief Torque scale, J_real / J_sim (default 1.0)
 *
 * Separate from thrScale because a deck adds mass near the centre, so the
 * inertia grows proportionally less than the mass does.
 */
PARAM_ADD(PARAM_FLOAT, torScale, &torqueScale)
/**
 * @brief Enable the online thrust-bias estimator (default 0)
 *
 * Restores the integral authority the guide's +-0.15 clip denies it. Leave it
 * off for measurement runs: it is an adaptive loop outside the policy, so it
 * would partly account for the tracking error you report.
 */
PARAM_ADD(PARAM_UINT8, adapt, &adaptEnable)
/** @brief Thrust-bias adaptation gain [scale / (m s)] */
PARAM_ADD(PARAM_FLOAT, adaptK, &adaptGain)
/** @brief Write 1 to clear the timing statistics */
PARAM_ADD(PARAM_UINT8, rstStats, &resetStatsReq)
/**
 * @brief Bench mode: run the controller selected by pag.ctrl at 60 Hz for its
 *        timing only, leaving the motors on the stock PID.
 *
 * Safe on the ground and in the air. Set pag.ctrl back to 0 before clearing it.
 */
PARAM_ADD(PARAM_UINT8, dry, &dryRun)
/**
 * @brief Guide attitude-rate source: 0 differentiate the attitude (matches the
 *        training code exactly), 1 gyro (default, and the only one that flies)
 *
 * Differentiating the Kalman attitude estimate at 60 Hz and multiplying by
 * D_COEFF_TOR = 20000 turns estimator jitter into a saturated torque command.
 * See PAG_RATE_* in pag_config.h.
 */
PARAM_ADD(PARAM_UINT8, rateSrc, &rateSource)
/**
 * @brief Scale on the network correction, 1.0 = the policy as trained
 *
 * The effective PAG bound becomes phiScale * phi. Ramp it up from 0 (guide
 * only) to find where the learned correction stops transferring, instead of
 * discovering it by crashing. Ignored by the guide-less TD3 actor.
 */
PARAM_ADD(PARAM_FLOAT, phiScale, &phiScale)
/** @brief Core clock used to convert cycles to microseconds */
PARAM_ADD(PARAM_UINT32 | PARAM_RONLY, cpuHz, &cpuHz)
/** @brief -1 if every variant is compiled in, else the only variant built */
PARAM_ADD(PARAM_INT8 | PARAM_RONLY, build, &buildVariant)
PARAM_GROUP_STOP(pag)

LOG_GROUP_START(pag)
/** @brief Active controller id */
LOG_ADD(LOG_UINT8, ctrl, &variantActive)
/** @brief Status bits, see PAG_ST_* */
LOG_ADD(LOG_UINT8, stat, &statusBits)
/**
 * @brief Sensor-convention check: bit 0 roll, 1 pitch, 2 yaw.
 *
 * A set bit means the gyro-derived rate and the differentiated attitude
 * disagree in sign on that axis, i.e. the state_t mapping is wrong. Must read
 * 0; anything else will diverge the moment that axis is given the motors.
 */
LOG_ADD(LOG_UINT8, cvChk, &cvCheck)
/** @brief Measured policy rate [Hz] */
LOG_ADD(LOG_UINT16, hz, &policyHz)
/** @brief Policy updates timed since the last pag.rstStats */
LOG_ADD(LOG_UINT32, nTick, &cycTotCount)
/** @brief Non-finite actions seen since the last reset */
LOG_ADD(LOG_UINT16, nFin, &nonFiniteCount)
/** @brief Cycles for the whole controller update */
LOG_ADD(LOG_UINT32, cycTot, &cycTot)
/** @brief Cycles to assemble the observation */
LOG_ADD(LOG_UINT32, cycObs, &cycObs)
/** @brief Cycles for the PID guide */
LOG_ADD(LOG_UINT32, cycGde, &cycGuide)
/** @brief Cycles for the network forward pass */
LOG_ADD(LOG_UINT32, cycNn, &cycNn)
/** @brief Latest update duration [us] */
LOG_ADD(LOG_FLOAT, usTot, &usTot)
/** @brief Minimum update duration since reset [us] */
LOG_ADD(LOG_FLOAT, usMin, &usMin)
/** @brief Mean update duration since reset [us] */
LOG_ADD(LOG_FLOAT, usAvg, &usAvg)
/** @brief Maximum update duration since reset [us] */
LOG_ADD(LOG_FLOAT, usMax, &usMax)
/** @brief Commanded collective thrust [N] */
LOG_ADD(LOG_FLOAT, thrSi, &logThrustSi)
/** @brief Collective scale actually applied (adapts only if pag.adapt is on) */
LOG_ADD(LOG_FLOAT, thrEst, &thrustScaleEff)
/** @brief Implied airframe mass, 0.027 kg * thrEst */
LOG_ADD(LOG_FLOAT, massEst, &massEstimate)
/** @brief Final normalised rotor commands */
LOG_ADD(LOG_FLOAT, a0, &logAction[0])
LOG_ADD(LOG_FLOAT, a1, &logAction[1])
LOG_ADD(LOG_FLOAT, a2, &logAction[2])
LOG_ADD(LOG_FLOAT, a3, &logAction[3])
/** @brief Guide (PID) rotor commands before the network correction */
LOG_ADD(LOG_FLOAT, g0, &logGuide[0])
LOG_ADD(LOG_FLOAT, g1, &logGuide[1])
LOG_ADD(LOG_FLOAT, g2, &logGuide[2])
LOG_ADD(LOG_FLOAT, g3, &logGuide[3])
LOG_GROUP_STOP(pag)
